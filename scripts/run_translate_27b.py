import gc
import json
import os
import subprocess
import time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sacrebleu
import torch
from huggingface_hub import whoami
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "BILGEM-AI/Bilge-gemma3-27b-translate"
MT_DIR = "/content/mt"
SOURCES_PATH = os.path.join(MT_DIR, "sources.json")
OUT_FULL = os.path.join(MT_DIR, "bilge_27b_full.json")
OUT_BLEU = os.path.join(MT_DIR, "mt_sacrebleu_results.json")
DEEPL_PATH = os.path.join(MT_DIR, "deepl_full.json")


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main():
    w = whoami()
    print(f"[{time.strftime('%H:%M:%S')}] hf ok: {bool(w.get('name'))} | user: {w.get('name')}", flush=True)
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    print(f"[{time.strftime('%H:%M:%S')}] AutoConfig ok: {cfg.model_type} {cfg.architectures}", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] Loading tokenizer & 8-bit model...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_cfg,
            device_map={"": 0},
        )
    except Exception as e:
        print(f"device_map={{'':0}} fallback to auto due to: {e}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[{time.strftime('%H:%M:%S')}] Loaded in {time.time()-t0:.1f}s | GPU allocated: {vram_gb:.2f} GB", flush=True)

    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        sources = json.load(f)

    if os.path.exists(OUT_FULL):
        with open(OUT_FULL, "r", encoding="utf-8") as f:
            out_data = json.load(f)
    else:
        out_data = {"model": MODEL_ID, "quantization": "bitsandbytes-8bit", "splits": {}}

    splits = [
        ("flores_en-tr", "Turkish"),
        ("flores_tr-en", "English"),
        ("wmt24pp_en-tr", "Turkish"),
    ]

    for split_name, tgt_lang in splits:
        s_data = sources[split_name]
        src_list = s_data["src"]
        ref_list = s_data["ref"]
        if split_name not in out_data["splits"]:
            entry = {"src": src_list, "ref": ref_list, "hyp": [], "tgt": tgt_lang}
            if "ids" in s_data:
                entry["ids"] = s_data["ids"]
            out_data["splits"][split_name] = entry
        else:
            entry = out_data["splits"][split_name]

        done_n = len(entry["hyp"])
        if done_n >= len(src_list):
            print(f"[{split_name}] Already complete ({done_n}/{len(src_list)})", flush=True)
            continue

        batch_size = 16
        idx = done_n
        t_split = time.time()
        while idx < len(src_list):
            cur_bs = min(batch_size, len(src_list) - idx)
            batch_src = src_list[idx : idx + cur_bs]
            prompts = []
            for s in batch_src:
                msgs = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": f"Translate the following segment into {tgt_lang}, without additional explanation.\n\n{s}",
                    },
                ]
                prompts.append(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))

            try:
                inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
                in_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=256,
                        do_sample=False,
                        repetition_penalty=1.0,
                    )
                gen_ids = outputs[:, in_len:]
                hyps = [tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size > 1:
                    batch_size = max(1, batch_size // 2)
                    print(f"[{split_name}] OOM at idx={idx}, reducing batch_size -> {batch_size}", flush=True)
                    continue
                raise

            entry["hyp"].extend(hyps)
            idx += cur_bs
            save_json(OUT_FULL, out_data)
            dt = time.time() - t_split
            rate = (idx - done_n) / max(dt, 1e-6)
            eta_m = (len(src_list) - idx) / max(rate, 1e-6) / 60.0
            print(f"[{time.strftime('%H:%M:%S')}] [{split_name}] {idx}/{len(src_list)} ({rate:.2f} sent/s, ETA {eta_m:.1f}m)", flush=True)

    # Free GPU memory before sacrebleu & COMET-22
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Immediate sacrebleu comparison
    with open(DEEPL_PATH, "r", encoding="utf-8") as f:
        deepl = json.load(f)
    sb_res = {"splits": {}}
    for split_name, _ in splits:
        b = out_data["splits"][split_name]
        d = deepl["splits"][split_name]
        sb_res["splits"][split_name] = {
            "n_sentences": len(b["src"]),
            "bilge_27b_8bit": {
                "bleu": round(sacrebleu.corpus_bleu(b["hyp"], [b["ref"]]).score, 2),
                "chrfpp": round(sacrebleu.corpus_chrf(b["hyp"], [b["ref"]], word_order=2).score, 2),
            },
            "deepl": {
                "bleu": round(sacrebleu.corpus_bleu(d["hyp"], [d["ref"]]).score, 2),
                "chrfpp": round(sacrebleu.corpus_chrf(d["hyp"], [d["ref"]], word_order=2).score, 2),
            },
        }
    save_json(OUT_BLEU, sb_res)
    print(f"[{time.strftime('%H:%M:%S')}] Saved sacrebleu results: {OUT_BLEU}", flush=True)

    # Install COMET-compatible pins and run score_comet.py in isolated subprocess
    print(f"[{time.strftime('%H:%M:%S')}] Installing unbabel-comet dependencies and running COMET-22...", flush=True)
    pip_cmd = 'pip install -q "transformers<5.0" "huggingface-hub<1.0" unbabel-comet==2.2.7'
    pr = subprocess.run(pip_cmd, shell=True, capture_output=True, text=True)
    print("pip comet rc:", pr.returncode, pr.stdout[-300:], pr.stderr[-300:], flush=True)
    cr = subprocess.run(["python3", "-u", "/content/score_comet.py"], capture_output=True, text=True)
    print(cr.stdout, flush=True)
    if cr.stderr:
        print("COMET STDERR:", cr.stderr[-1500:], flush=True)
    if cr.returncode != 0:
        raise RuntimeError(f"score_comet.py failed rc={cr.returncode}")

    with open(os.path.join(MT_DIR, "DONE"), "w") as df:
        df.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(f"[{time.strftime('%H:%M:%S')}] ALL MT + COMET DONE!", flush=True)


if __name__ == "__main__":
    main()
