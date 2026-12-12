import glob
import json
import os
import shutil
import subprocess
import time

os.makedirs("/content/evals", exist_ok=True)
env = os.environ.copy()
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"

SUITES = [
    (
        "A",
        [
            "lm_eval",
            "--model", "hf",
            "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
            "--device", "cuda:0",
            "--batch_size", "auto:4",
            "--max_batch_size", "32",
            "--include_path", "/content/cetvel/tasks",
            "--tasks", "belebele_tr,xcopa_tr,nli_tr,news_cat,ironytr,sts_tr,trclaim19,xfact_tr,turkish_plu,circumflex_tr,turkishmmlu",
            "--output_path", "/content/evals/A",
            "--log_samples",
        ],
    ),
    (
        "B",
        [
            "lm_eval",
            "--model", "hf",
            "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
            "--device", "cuda:0",
            "--batch_size", "auto:4",
            "--max_batch_size", "32",
            "--tasks", "global_mmlu_full_tr,include_base_44_turkish,global_piqa_parallel_cloze_tur_latn,global_piqa_nonparallel_cloze_tur_latn",
            "--output_path", "/content/evals/B",
            "--log_samples",
        ],
    ),
    (
        "C1",
        [
            "lm_eval",
            "--model", "hf",
            "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
            "--device", "cuda:0",
            "--batch_size", "auto:4",
            "--max_batch_size", "32",
            "--include_path", "/content/cetvel/tasks",
            "--tasks", "bilmecebench,turkce_atasozleri",
            "--gen_kwargs", "repetition_penalty=1.0,do_sample=False",
            "--output_path", "/content/evals/C1",
            "--log_samples",
        ],
    ),
    (
        "C2",
        [
            "lm_eval",
            "--model", "hf",
            "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
            "--device", "cuda:0",
            "--batch_size", "auto:4",
            "--max_batch_size", "32",
            "--include_path", "/content/cetvel/tasks",
            "--tasks", "gecturk_generation,tr-wikihow-summ",
            "--limit", "1000",
            "--gen_kwargs", "repetition_penalty=1.0,do_sample=False",
            "--output_path", "/content/evals/C2",
            "--log_samples",
        ],
    ),
]

for tag, cmd in SUITES:
    out_dir = f"/content/evals/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    log_path = f"/content/evals/{tag}.log"
    print(f"[{time.strftime('%H:%M:%S')}] START suite {tag}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, cwd="/content/cetvel", env=env, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = round(time.time() - t0, 1)
    rc = proc.returncode

    candidates = sorted(
        glob.glob(f"{out_dir}/**/results_*.json", recursive=True),
        key=os.path.getmtime,
        reverse=True,
    )
    copied_path = None
    if candidates:
        copied_path = f"/content/evals/{tag}_results.json"
        shutil.copy2(candidates[0], copied_path)

    status = {
        "tag": tag,
        "rc": rc,
        "elapsed_sec": elapsed,
        "results_file": copied_path,
        "source_file": candidates[0] if candidates else None,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(f"/content/evals/{tag}.status.json", "w") as sf:
        json.dump(status, sf, indent=2)
    print(f"[{time.strftime('%H:%M:%S')}] DONE suite {tag}: rc={rc} elapsed={elapsed}s results={copied_path}", flush=True)

print(f"[{time.strftime('%H:%M:%S')}] ALL SUITES FINISHED", flush=True)
