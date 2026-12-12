import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_FLAX"] = "0"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import shutil
import sacrebleu
from comet import download_model, load_from_checkpoint

MT_DIR = "/content/mt"
BILGE_PATH = os.path.join(MT_DIR, "bilge_27b_full.json")
DEEPL_PATH = os.path.join(MT_DIR, "deepl_full.json")
OUT_JSON = os.path.join(MT_DIR, "mt_comparison_results.json")
OUT_MD = os.path.join(MT_DIR, "MT_SUMMARY.md")


def main():
    with open(BILGE_PATH, "r", encoding="utf-8") as f:
        bilge = json.load(f)
    with open(DEEPL_PATH, "r", encoding="utf-8") as f:
        deepl = json.load(f)

    print("Loading COMET-22 (Unbabel/wmt22-comet-da)...", flush=True)
    ckpt = download_model("Unbabel/wmt22-comet-da")
    comet_model = load_from_checkpoint(ckpt)

    results = {"splits": {}}
    lines = [
        "# Bilge-gemma3-27b-translate (8-bit) vs DeepL — Full 3,022 Benchmark",
        "",
        "| Split | N | Model | BLEU | chrF++ | COMET-22 |",
        "|---|---:|---|---:|---:|---:|",
    ]

    for split_name in ["flores_en-tr", "flores_tr-en", "wmt24pp_en-tr"]:
        b = bilge["splits"][split_name]
        d = deepl["splits"][split_name]
        assert len(b["src"]) == len(b["ref"]) == len(b["hyp"]) == len(d["hyp"]), f"Mismatch on {split_name}"
        src = b["src"]
        ref = b["ref"]
        b_hyp = b["hyp"]
        d_hyp = d["hyp"]

        b_bleu = round(sacrebleu.corpus_bleu(b_hyp, [ref]).score, 2)
        b_chrf = round(sacrebleu.corpus_chrf(b_hyp, [ref], word_order=2).score, 2)
        d_bleu = round(sacrebleu.corpus_bleu(d_hyp, [ref]).score, 2)
        d_chrf = round(sacrebleu.corpus_chrf(d_hyp, [ref], word_order=2).score, 2)

        b_data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src, b_hyp, ref)]
        d_data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src, d_hyp, ref)]
        b_comet = round(float(comet_model.predict(b_data, batch_size=64, gpus=1, num_workers=0, progress_bar=False).system_score), 4)
        d_comet = round(float(comet_model.predict(d_data, batch_size=64, gpus=1, num_workers=0, progress_bar=False).system_score), 4)

        results["splits"][split_name] = {
            "n_sentences": len(src),
            "bilge_27b_8bit": {"bleu": b_bleu, "chrfpp": b_chrf, "comet22": b_comet},
            "deepl": {"bleu": d_bleu, "chrfpp": d_chrf, "comet22": d_comet},
            "delta_bilge_minus_deepl": {
                "bleu": round(b_bleu - d_bleu, 2),
                "chrfpp": round(b_chrf - d_chrf, 2),
                "comet22": round(b_comet - d_comet, 4),
            },
        }
        lines.append(f"| {split_name} | {len(src)} | Bilge-gemma3-27b-translate (8-bit) | {b_bleu:.2f} | {b_chrf:.2f} | {b_comet:.4f} |")
        lines.append(f"| {split_name} | {len(src)} | DeepL | {d_bleu:.2f} | {d_chrf:.2f} | {d_comet:.4f} |")
        print(f"[{split_name}] Bilge 8-bit: BLEU={b_bleu} chrF++={b_chrf} COMET={b_comet} | DeepL: BLEU={d_bleu} chrF++={d_chrf} COMET={d_comet}", flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    drive_dir = "/content/drive/MyDrive/bilge_mt_results"
    if os.path.exists("/content/drive/MyDrive"):
        os.makedirs(drive_dir, exist_ok=True)
        for p in [BILGE_PATH, OUT_JSON, OUT_MD]:
            shutil.copy2(p, os.path.join(drive_dir, os.path.basename(p)))
        print("Copied MT results to Google Drive:", drive_dir, flush=True)


if __name__ == "__main__":
    main()
