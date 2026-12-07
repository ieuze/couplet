#!/usr/bin/env python3
"""Helper wrapper around `google-colab-cli` (`colab`) to probe GPUs and launch remote training.

Examples:
  # Check which GPU Google Colab can currently allocate (H100 -> A100 -> G4)
  python scripts/run_on_colab.py --probe

  # Run 2-minute smoke test on the first available GPU
  python scripts/run_on_colab.py --stage smoke --repo-url https://github.com/ieuze/couplet-qwen.git

  # Run full Stage-1 + Stage-2 training for Qwen3.5-2B-Base
  python scripts/run_on_colab.py --stage all --model Qwen/Qwen3.5-2B-Base --mode full
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GPU_PRIORITY = ("H100", "A100", "G4")

PROBE_PAYLOAD = r"""
import subprocess
cmd = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"]
out = subprocess.check_output(cmd, text=True).strip()
print("COLAB_GPU_OK:", out)
"""

REMOTE_RUNNER_TEMPLATE = r"""
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = {repo_url!r}
BRANCH = {branch!r}
STAGE = {stage!r}
MODEL_ID = {model_id!r}
MODE = {mode!r}
RUN_NAME = {run_name!r}
HF_REPO = {hf_repo!r}
DRIVE_DIR = Path("/content/drive/MyDrive/couplet-qwen")
WORK_DIR = Path("/content/couplet-qwen")

def sh(cmd: str, cwd: Path | None = None) -> None:
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=str(cwd) if cwd else None)

sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader")

# 1. Clone or update repo (uses GH_TOKEN if set for private repos)
gh_token = os.environ.get("GH_TOKEN", "")
clone_url = REPO_URL
if gh_token and clone_url.startswith("https://github.com/"):
    clone_url = clone_url.replace("https://github.com/", f"https://x-access-token:{gh_token}@github.com/")

if WORK_DIR.exists():
    sh(f"git fetch origin && git checkout {BRANCH} && git pull --ff-only", cwd=WORK_DIR)
else:
    sh(f"git clone --branch {BRANCH} --depth 1 '{clone_url}' {WORK_DIR}")

# 2. Install training dependencies & Qwen3.5 accelerated kernels
sh("pip install -q --upgrade pip uv")
sh("uv pip install --system -q -e '.[data,train,eval]'")
sh(
    "uv pip install --system -q flash-linear-attention causal-conv1d "
    "|| echo 'WARN: optional kernel install failed'"
)

# 3. Prepare leak-free dataset splits
sh("couplet-prepare --output-dir data/processed", cwd=WORK_DIR)

out_root = DRIVE_DIR / RUN_NAME if DRIVE_DIR.parent.exists() else WORK_DIR / "outputs" / RUN_NAME
out_root.mkdir(parents=True, exist_ok=True)
sft_dir = out_root / "sft"
grpo_dir = out_root / "grpo"

if STAGE == "smoke":
    sh(
        f"couplet-sft --model-id '{MODEL_ID}' --mode {MODE} --output-dir '{sft_dir}' "
        "--max-train-samples 2000 --max-steps 10 --batch-size 32 "
        "--grad-accum 1 --eval-fraction 0.5",
        cwd=WORK_DIR,
    )
    sh(
        f"couplet-grpo --model-path '{sft_dir}/final' --output-dir '{grpo_dir}' "
        f"--max-samples 128 --max-steps 5 --batch-size 8 --grad-accum 1 --num-generations 4",
        cwd=WORK_DIR,
    )
elif STAGE in ("sft", "all"):
    sh(
        f"couplet-sft --model-id '{MODEL_ID}' --mode {MODE} --output-dir '{sft_dir}' "
        f"--epochs 2.0 --batch-size 128 --grad-accum 2 --eval-fraction 0.25",
        cwd=WORK_DIR,
    )

if STAGE in ("grpo", "all"):
    sh(
        f"couplet-grpo --model-path '{sft_dir}/final' --output-dir '{grpo_dir}' "
        f"--max-samples 10000 --max-steps 1200 --batch-size 32 --grad-accum 2 --num-generations 8",
        cwd=WORK_DIR,
    )

if HF_REPO and os.environ.get("HF_TOKEN"):
    target_dir = grpo_dir / "final" if (grpo_dir / "final").exists() else sft_dir / "final"
    sh(
        f"python -c \"from huggingface_hub import HfApi; "
        f"api = HfApi(token=os.environ['HF_TOKEN']); "
        f"api.create_repo('{HF_REPO}', exist_ok=True, private=True); "
        f"api.upload_folder(folder_path='{target_dir}', repo_id='{HF_REPO}')\"",
        cwd=WORK_DIR,
    )
print("REMOTE_TRAINING_DONE:", out_root)
"""


def probe_gpu(gpus: tuple[str, ...], alloc_timeout_s: int = 35) -> str | None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(PROBE_PAYLOAD)
        script_path = Path(tf.name)
    try:
        for gpu in gpus:
            print(f"[probe] Trying Colab GPU={gpu} (timeout={alloc_timeout_s}s) ...", flush=True)
            try:
                proc = subprocess.run(
                    ["colab", "run", "--gpu", gpu, "--timeout", "30", str(script_path)],
                    capture_output=True,
                    text=True,
                    timeout=alloc_timeout_s,
                )
            except subprocess.TimeoutExpired:
                print(f"[probe] {gpu} timed out after {alloc_timeout_s}s during VM allocation")
                continue
            if proc.returncode == 0 and "COLAB_GPU_OK:" in proc.stdout:
                line = [ln for ln in proc.stdout.splitlines() if "COLAB_GPU_OK:" in ln][-1]
                print(f"[probe] SUCCESS on {gpu}: {line}")
                return gpu
            err = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            print(f"[probe] {gpu} unavailable: {' | '.join(err)}")
    finally:
        script_path.unlink(missing_ok=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe or launch couplet training via colab CLI")
    parser.add_argument("--probe", action="store_true", help="Only probe H100/A100/G4 availability")
    parser.add_argument(
        "--gpu", type=str, default="auto", choices=("auto", "H100", "A100", "G4", "L4")
    )
    parser.add_argument("--stage", choices=("smoke", "sft", "grpo", "all"), default="smoke")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B-Base")
    parser.add_argument("--mode", choices=("full", "lora"), default="full")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--repo-url", type=str, default="https://github.com/ieuze/couplet-qwen.git")
    parser.add_argument("--branch", type=str, default="main")
    parser.add_argument("--hf-repo", type=str, default="")
    parser.add_argument("--keep", action="store_true", help="Keep Colab session alive after script")
    args = parser.parse_args()

    if args.probe:
        chosen = probe_gpu(GPU_PRIORITY)
        sys.exit(0 if chosen else 1)

    gpu = args.gpu
    if gpu == "auto":
        gpu = probe_gpu(GPU_PRIORITY)
        if not gpu:
            print("[error] No H100/A100/G4 GPU currently allocatable on Colab.", file=sys.stderr)
            sys.exit(2)

    short_model = args.model.split("/")[-1].lower().replace(".", "")
    run_name = args.run_name or f"{short_model}-{args.mode}-{args.stage}"
    payload = REMOTE_RUNNER_TEMPLATE.format(
        repo_url=args.repo_url,
        branch=args.branch,
        stage=args.stage,
        model_id=args.model,
        mode=args.mode,
        run_name=run_name,
        hf_repo=args.hf_repo,
    )

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(payload)
        script_path = Path(tf.name)

    cmd = ["colab", "run", "--gpu", gpu, "--high-mem", "--timeout", "0"]
    if args.keep:
        cmd.append("--keep")
    for env_key in ("GH_TOKEN", "HF_TOKEN"):
        if os.environ.get(env_key):
            cmd.extend(["--env", f"{env_key}={os.environ[env_key]}"])
    cmd.append(str(script_path))

    try:
        print(f"[launch] Running stage={args.stage} model={args.model} mode={args.mode} on {gpu}")
        res = subprocess.run(cmd)
        sys.exit(res.returncode)
    finally:
        script_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
