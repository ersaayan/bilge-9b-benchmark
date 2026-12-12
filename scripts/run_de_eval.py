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
    ("D", [
        "lm_eval", "--model", "hf",
        "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
        "--device", "cuda:0", "--batch_size", "auto:4", "--max_batch_size", "32",
        "--tasks", "turkishmmlu,xnli_tr",
        "--output_path", "/content/evals/D", "--log_samples",
    ]),
    ("E", [
        "lm_eval", "--model", "hf",
        "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
        "--device", "cuda:0", "--batch_size", "auto:4", "--max_batch_size", "32",
        "--include_path", "/content/cetvel/tasks",
        "--tasks", "check_worthiness,relevance_judgment,turkish_plu_goal_inference,turkish_plu_next_event_prediction,turkish_plu_step_inference,turkish_plu_step_ordering",
        "--output_path", "/content/evals/E", "--log_samples",
    ]),
    ("C2_200", [
        "lm_eval", "--model", "hf",
        "--model_args", "pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True",
        "--device", "cuda:0", "--batch_size", "8",
        "--include_path", "/content/cetvel/tasks",
        "--tasks", "gecturk_generation,tr-wikihow-summ",
        "--limit", "200",
        "--gen_kwargs", "repetition_penalty=1.0,do_sample=False",
        "--output_path", "/content/evals/C2_200", "--log_samples",
    ]),
]

for tag, cmd in SUITES:
    out_dir = f"/content/evals/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    for f in [f"/content/evals/{tag}.status.json", f"/content/evals/{tag}_results.json"]:
        if os.path.exists(f):
            os.remove(f)
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] START {tag}", flush=True)
    t0 = time.time()
    with open(f"/content/evals/{tag}.log", "w") as lf:
        rc = subprocess.run(cmd, cwd="/content/cetvel", env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 1)
    cands = sorted(glob.glob(f"{out_dir}/**/results_*.json", recursive=True), key=os.path.getmtime, reverse=True)
    copied = None
    if cands:
        copied = f"/content/evals/{tag}_results.json"
        shutil.copy2(cands[0], copied)
    with open(f"/content/evals/{tag}.status.json", "w") as sf:
        json.dump({"tag": tag, "rc": rc, "elapsed_sec": elapsed, "results_file": copied}, sf, indent=2)
    ts2 = time.strftime("%H:%M:%S")
    print(f"[{ts2}] DONE {tag} rc={rc} {elapsed}s", flush=True)
