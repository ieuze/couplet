#!/usr/bin/env python3
# ruff: noqa: E501
"""Fault-tolerant Colab training supervisor for couplet-qwen.

Solves all four real-world Colab CLI failure modes:
  1. Transient 503 allocation errors -> retries A100/T4 cleanly until allocated.
  2. 15-minute idle reclamation -> keeps a BUSY kernel WebSocket alive in 8-minute
     rolling keep-alive slices while remote training runs under nohup.
  3. 60-minute proxy token expiry -> rolling 8-minute slices re-enter `colab exec`
     so colab-cli automatically refreshes expiring runtime proxy tokens.
  4. Sudden VM preemption -> syncs latest checkpoint tarballs (~400 steps) and
     final models back to local disk and seamlessly resumes on a fresh VM.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SESSION = "couplet-train"
TARGET = "both"
REPO_DIR = Path("/home/user/repos/couplet-qwen")
SYNC_DIR = REPO_DIR / "artifacts" / "colab_sync"
LOG_FILE = SYNC_DIR / "supervisor.log"

KEEPALIVE_SLICE_SEC = 420  # 7 minutes (< 15m idle limit, << 60m token expiry)
KEEPALIVE_TICK_SEC = 30


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    line = f"[{ts}Z] {msg}"
    print(line, flush=True)
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + "\n" + r.stderr).strip()
    except subprocess.TimeoutExpired as exc:
        out = ""
        if exc.stdout:
            s = exc.stdout.decode(errors="ignore") if isinstance(exc.stdout, bytes) else exc.stdout
            out += s
        if exc.stderr:
            s = exc.stderr.decode(errors="ignore") if isinstance(exc.stderr, bytes) else exc.stderr
            out += s
        return 124, f"TIMEOUT({timeout}s)\n{out[-400:]}"


def colab_exec_script(
    code: str,
    timeout: int = 90,
    retries: int = 3,
    env_vars: dict[str, str] | None = None,
) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        path = Path(tf.name)
    try:
        for attempt in range(1, retries + 1):
            cmd = ["colab", "exec", "-s", SESSION, "--timeout", str(max(25, timeout - 15))]
            if env_vars:
                for k, v in env_vars.items():
                    cmd.extend(["--env", f"{k}={v}"])
            cmd.extend(["-f", str(path)])
            rc, out = run_cmd(cmd, timeout=timeout)
            if rc == 0 and "RuntimeError: Connection was lost." not in out:
                return True, out
            if "not found" in out.lower() or "404" in out:
                return False, out
            log(f"colab exec attempt {attempt}/{retries} failed (rc={rc}), retrying...")
            time.sleep(3)
        return False, out
    finally:
        path.unlink(missing_ok=True)


def ssh_download_tar(remote_cwd: str, target_rel: str, local_tar: Path, timeout: int = 900) -> bool:
    """Stream a remote directory as a tar archive over `colab ssh` (zero RAM buffering)."""
    local_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_tar.with_suffix(local_tar.suffix + ".part")
    cmd = [
        "colab",
        "ssh",
        "-s",
        SESSION,
        "--force",
        "--",
        "tar",
        "-cf",
        "-",
        "-C",
        remote_cwd,
        target_rel,
    ]
    for attempt in range(1, 4):
        try:
            with tmp_path.open("wb") as out_f:
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                )
            if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 1024:
                tmp_path.replace(local_tar)
                return True
            err = (proc.stderr or b"").decode(errors="ignore")[-240:]
            log(
                f"ssh_download_tar {remote_cwd}/{target_rel} attempt {attempt} failed rc={proc.returncode}: {err}"
            )
        except subprocess.TimeoutExpired:
            log(
                f"ssh_download_tar {remote_cwd}/{target_rel} attempt {attempt} timed out ({timeout}s)"
            )
        time.sleep(3)
    return False


def ssh_upload_tar(
    local_tar: Path, remote_dest_dir: str, done_flag: str | None = None, timeout: int = 900
) -> bool:
    """Stream a local tar archive directly into a remote directory over `colab ssh`."""
    tail = f" && touch {done_flag}" if done_flag else ""
    remote_cmd = f"mkdir -p /content/logs {remote_dest_dir} && tar -xf - -C {remote_dest_dir}{tail}"
    cmd = ["colab", "ssh", "-s", SESSION, "--force", "--", "bash", "-lc", remote_cmd]
    for attempt in range(1, 4):
        try:
            with local_tar.open("rb") as in_f:
                proc = subprocess.run(
                    cmd,
                    stdin=in_f,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                )
            if proc.returncode == 0:
                return True
            err = (proc.stderr or b"").decode(errors="ignore")[-240:]
            log(
                f"ssh_upload_tar {local_tar.name} attempt {attempt} failed rc={proc.returncode}: {err}"
            )
        except subprocess.TimeoutExpired:
            log(f"ssh_upload_tar {local_tar.name} attempt {attempt} timed out ({timeout}s)")
        time.sleep(3)
    return False


def session_alive() -> bool:
    rc, out = run_cmd(["colab", "sessions"], timeout=30)
    return rc == 0 and f"[{SESSION}]" in out


def allocate_gpu() -> str:
    """Allocate the highest currently-available GPU, retrying through Google 503s."""
    # Check if already alive first
    if session_alive():
        log(f"Reusing existing live session '{SESSION}'")
        return "EXISTING"

    attempt = 0
    while True:
        attempt += 1
        # Every 5th attempt also probe H100/A100/G4; otherwise fast-try A100 then T4.
        candidates = (
            [("H100", 20), ("A100", 20), ("G4", 20), ("L4", 20), ("T4", 55)]
            if attempt % 5 == 1
            else [("A100", 15), ("T4", 55)]
        )
        for gpu, t_sec in candidates:
            log(f"[alloc #{attempt}] Trying Colab GPU={gpu} (timeout={t_sec}s)...")
            rc, out = run_cmd(["colab", "start", "-s", SESSION, "--gpu", gpu], timeout=t_sec)
            if rc == 0:
                log(f"[alloc] SUCCESS! Allocated {gpu} as '{SESSION}'")
                # Clean any unexpected stray sessions that might have assigned late
                cleanup_stray_sessions()
                return gpu
            # Wait briefly and see if it succeeded right after timeout
            if session_alive():
                log(f"[alloc] Session '{SESSION}' came online right after timeout ({gpu})")
                cleanup_stray_sessions()
                return gpu
            log(f"[alloc] {gpu} unavailable (rc={rc})")

        log("[alloc] All GPUs returned 503/timeout; sleeping 60s before next retry...")
        time.sleep(60)


def cleanup_stray_sessions() -> None:
    rc, out = run_cmd(["colab", "sessions"], timeout=30)
    if rc != 0:
        return
    for line in out.splitlines():
        if line.startswith("[?] "):
            endpoint = line.split()[1]
            log(f"Stopping stray unnamed Colab session: {endpoint}")
            run_cmd(["colab", "stop", "-s", endpoint], timeout=30)


def get_gh_token() -> str:
    rc, out = run_cmd(["gh", "auth", "token"], timeout=15)
    if rc != 0 or not out.strip():
        raise RuntimeError("Failed to get GitHub token from `gh auth token`")
    return out.strip()


def bootstrap_remote() -> dict[str, object]:
    """Install deps, clone repo cleanly, prepare splits, and detect GPU capability."""
    gh_tok = get_gh_token()
    code = r"""
import json, os, subprocess, torch

def sh(cmd, cwd=None):
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)

tok = os.environ["GH_TOKEN"]
if not os.path.exists("/content/couplet-qwen"):
    sh(f"git clone --depth 1 https://x-access-token:{tok}@github.com/ieuze/couplet-qwen.git /content/couplet-qwen")
else:
    sh("git pull --ff-only", cwd="/content/couplet-qwen")

if not os.path.exists("/content/.deps_ready"):
    sh("pip install -q uv")
    sh("uv pip install --system -q --upgrade transformers peft trl accelerate datasets safetensors pypinyin pydantic httpx tabulate")
    sh("uv pip install --system -q --no-deps -e /content/couplet-qwen")
    open("/content/.deps_ready", "w").close()

if not os.path.exists("/content/couplet-qwen/data/processed/train_clean.jsonl"):
    sh("couplet-prepare --output-dir /content/couplet-qwen/data/processed", cwd="/content/couplet-qwen")

cap = torch.cuda.get_device_capability()
name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
print("GPU_INFO_JSON:" + json.dumps({"name": name, "cap": list(cap), "vram_gb": vram_gb}), flush=True)
"""
    ok, out = colab_exec_script(code, timeout=360, retries=3, env_vars={"GH_TOKEN": gh_tok})
    if not ok:
        raise RuntimeError(f"Bootstrap failed:\n{out[-1000:]}")
    for line in out.splitlines():
        if line.startswith("GPU_INFO_JSON:"):
            info = json.loads(line.split("GPU_INFO_JSON:", 1)[1])
            log(f"[bootstrap] Ready: {info}")
            return info
    raise RuntimeError(f"Bootstrap did not report GPU_INFO_JSON:\n{out[-800:]}")


def restore_local_state_to_remote() -> None:
    """Upload any locally backed-up checkpoints/final models onto a freshly allocated VM."""
    restore_map = [
        ("2b_sft_final.tar.gz", "/content/runs/qwen35_2b/sft/final", "/content/logs/2b_sft.DONE"),
        ("2b_sft_ckpt.tar.gz", "/content/runs/qwen35_2b/sft", None),
        ("2b_grpo_final.tar.gz", "/content/runs/qwen35_2b", "/content/logs/2b_all.DONE"),
        (
            "08b_sft_final.tar.gz",
            "/content/runs/qwen35_08b/sft/final",
            "/content/logs/08b_sft.DONE",
        ),
        ("08b_sft_ckpt.tar.gz", "/content/runs/qwen35_08b/sft", None),
        ("08b_grpo_final.tar.gz", "/content/runs/qwen35_08b", "/content/logs/08b_all.DONE"),
    ]
    for fname, dest_dir, done_flag in restore_map:
        if TARGET == "08b" and fname.startswith("2b_"):
            continue
        if TARGET == "2b" and fname.startswith("08b_"):
            continue
        local_tar = SYNC_DIR / fname
        if not local_tar.exists():
            continue
        # Skip restoring intermediate SFT ckpt if final SFT or all-DONE already exists
        if fname == "2b_sft_ckpt.tar.gz" and (
            (SYNC_DIR / "2b_sft_final.tar.gz").exists()
            or (SYNC_DIR / "2b_grpo_final.tar.gz").exists()
        ):
            continue
        if fname == "08b_sft_ckpt.tar.gz" and (
            (SYNC_DIR / "08b_sft_final.tar.gz").exists()
            or (SYNC_DIR / "08b_grpo_final.tar.gz").exists()
        ):
            continue
        if fname == "2b_sft_final.tar.gz" and (SYNC_DIR / "2b_grpo_final.tar.gz").exists():
            continue
        if fname == "08b_sft_final.tar.gz" and (SYNC_DIR / "08b_grpo_final.tar.gz").exists():
            continue

        log(f"[restore] Streaming {fname} ({local_tar.stat().st_size / 1e6:.1f} MB) -> {dest_dir}")
        if not ssh_upload_tar(local_tar, dest_dir, done_flag=done_flag):
            raise RuntimeError(f"Failed to stream-upload {fname}")
        log(f"[restore] Unpacked {fname} cleanly.")


def launch_remote_pipeline(gpu_info: dict[str, object]) -> None:
    """Start idempotent 2B + 0.8B SFT+GRPO+Eval pipeline in remote background (skips DONE stages)."""
    cap_major = int(gpu_info["cap"][0])  # type: ignore[index]
    vram_gb = float(gpu_info["vram_gb"])  # type: ignore[arg-type]

    # Pick fastest safe config for the allocated GPU tier
    if cap_major >= 8 and vram_gb >= 36:
        # A100 / H100 / G4: huge VRAM + native BF16
        sft_2b_args = "--mode full --batch-size 64 --eval-batch-size 128 --grad-accum 2 --max-length 96 --save-steps 1000 --lr 2e-5"
        sft_08b_args = "--mode full --batch-size 128 --eval-batch-size 128 --grad-accum 1 --max-length 96 --save-steps 1000 --lr 2e-5"
        grpo_2b_args = "--batch-size 16 --grad-accum 2 --num-generations 8"
        grpo_08b_args = "--batch-size 32 --grad-accum 1 --num-generations 8"
    elif cap_major >= 8 and vram_gb >= 20:
        # L4 (23GB Ada sm_89): native BF16! Full SFT fits 0.8B comfortably; high-rank BF16 LoRA for 2B.
        sft_2b_args = "--mode lora --lora-r 64 --lora-alpha 128 --batch-size 32 --eval-batch-size 64 --grad-accum 4 --max-length 64 --save-steps 600 --lr 2e-4"
        sft_08b_args = "--mode full --batch-size 32 --eval-batch-size 64 --grad-accum 4 --max-length 64 --save-steps 2000 --lr 2e-5 --grad-checkpointing"
        grpo_2b_args = "--batch-size 8 --grad-accum 2 --num-generations 4 --grad-checkpointing"
        grpo_08b_args = "--batch-size 8 --grad-accum 2 --num-generations 4 --grad-checkpointing"
    else:
        # T4 (15GB Turing sm_75): proven zero-OOM NO-GC fast_loss FP16 LoRA sweet spot
        sft_2b_args = "--mode lora --lora-r 64 --lora-alpha 128 --batch-size 16 --eval-batch-size 32 --grad-accum 8 --max-length 64 --save-steps 400 --lr 2e-4"
        sft_08b_args = "--mode lora --lora-r 64 --lora-alpha 128 --batch-size 16 --eval-batch-size 64 --grad-accum 8 --max-length 64 --save-steps 400 --lr 2e-4"
        grpo_2b_args = "--batch-size 4 --grad-accum 4 --num-generations 4 --grad-checkpointing"
        grpo_08b_args = "--batch-size 8 --grad-accum 2 --num-generations 4 --grad-checkpointing"

    skip_2b = "true" if TARGET == "08b" else "false"
    skip_08b = "true" if TARGET == "2b" else "false"

    remote_sh = f"""#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_TELEMETRY=1

cd /content/couplet-qwen
mkdir -p /content/logs /content/runs

if [[ "{skip_2b}" != "true" && ! -f /content/logs/2b_all.DONE ]]; then
  if [[ ! -f /content/logs/2b_sft.DONE ]]; then
    echo "================ [2B] STAGE 1: SFT $(date -u) ================"
    couplet-sft \\
      --model-id Qwen/Qwen3.5-2B-Base \\
      --output-dir /content/runs/qwen35_2b/sft \\
      --epochs 1.0 --eval-fraction 0.25 \\
      --resume-from-checkpoint auto \\
      {sft_2b_args}
    touch /content/logs/2b_sft.DONE
  fi

  if [[ ! -f /content/runs/qwen35_2b/eval_sft/metrics.json ]]; then
    echo "================ [2B] STAGE 1 EVAL $(date -u) ================"
    couplet-eval \\
      --backend hf --model-path /content/runs/qwen35_2b/sft/final \\
      --model-name qwen35-2b-sft \\
      --classical-file data/processed/test_classical.jsonl --classical-limit 400 \\
      --modern-file data/test_modern.jsonl \\
      --output-dir /content/runs/qwen35_2b/eval_sft
  fi

  if [[ ! -f /content/logs/2b_grpo.DONE ]]; then
    echo "================ [2B] STAGE 2: GRPO $(date -u) ================"
    couplet-grpo \\
      --model-path /content/runs/qwen35_2b/sft/final \\
      --output-dir /content/runs/qwen35_2b/grpo \\
      --max-samples 10000 --max-steps 600 \\
      --beta 0.04 --lr 1e-5 \\
      {grpo_2b_args}
    touch /content/logs/2b_grpo.DONE
  fi

  echo "================ [2B] STAGE 2 EVAL $(date -u) ================"
  couplet-eval \\
    --backend hf --model-path /content/runs/qwen35_2b/grpo/final \\
    --model-name qwen35-2b-grpo \\
    --classical-file data/processed/test_classical.jsonl --classical-limit 2000 \\
    --modern-file data/test_modern.jsonl \\
    --output-dir /content/runs/qwen35_2b/eval_grpo
  touch /content/logs/2b_all.DONE
fi

if [[ "{skip_08b}" != "true" && ! -f /content/logs/08b_all.DONE ]]; then
  if [[ ! -f /content/logs/08b_sft.DONE ]]; then
    echo "================ [0.8B] STAGE 1: SFT $(date -u) ================"
    couplet-sft \\
      --model-id Qwen/Qwen3.5-0.8B-Base \\
      --output-dir /content/runs/qwen35_08b/sft \\
      --epochs 1.0 --eval-fraction 0.25 \\
      --resume-from-checkpoint auto \\
      {sft_08b_args}
    touch /content/logs/08b_sft.DONE
  fi

  if [[ ! -f /content/runs/qwen35_08b/eval_sft/metrics.json ]]; then
    echo "================ [0.8B] STAGE 1 EVAL $(date -u) ================"
    couplet-eval \\
      --backend hf --model-path /content/runs/qwen35_08b/sft/final \\
      --model-name qwen35-08b-sft \\
      --classical-file data/processed/test_classical.jsonl --classical-limit 400 \\
      --modern-file data/test_modern.jsonl \\
      --output-dir /content/runs/qwen35_08b/eval_sft
  fi

  if [[ ! -f /content/logs/08b_grpo.DONE ]]; then
    echo "================ [0.8B] STAGE 2: GRPO $(date -u) ================"
    couplet-grpo \\
      --model-path /content/runs/qwen35_08b/sft/final \\
      --output-dir /content/runs/qwen35_08b/grpo \\
      --max-samples 10000 --max-steps 600 \\
      --beta 0.04 --lr 1e-5 \\
      {grpo_08b_args}
    touch /content/logs/08b_grpo.DONE
  fi

  echo "================ [0.8B] STAGE 2 EVAL $(date -u) ================"
  couplet-eval \\
    --backend hf --model-path /content/runs/qwen35_08b/grpo/final \\
    --model-name qwen35-08b-grpo \\
    --classical-file data/processed/test_classical.jsonl --classical-limit 2000 \\
    --modern-file data/test_modern.jsonl \\
    --output-dir /content/runs/qwen35_08b/eval_grpo
  touch /content/logs/08b_all.DONE
fi

echo "================ PIPELINE COMPLETE $(date -u) ================"
touch /content/logs/pipeline.DONE
"""
    launch_code = f"""
import os, subprocess
os.makedirs("/content/logs", exist_ok=True)
# Avoid duplicate launch if already running
running = subprocess.check_output("ps -ef | grep 'run_full.sh' | grep -v grep | wc -l", shell=True, text=True).strip()
if int(running) > 0:
    print("ALREADY_RUNNING", flush=True)
else:
    with open("/content/logs/run_full.sh", "w") as f:
        f.write({remote_sh!r})
    os.chmod("/content/logs/run_full.sh", 0o755)
    with open("/content/logs/train_full.log", "a") as lf:
        p = subprocess.Popen(
            ["nohup", "bash", "/content/logs/run_full.sh"],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print("LAUNCHED_PID:", p.pid, flush=True)
"""
    ok, out = colab_exec_script(launch_code, timeout=60)
    if not ok:
        raise RuntimeError(f"Failed to launch remote pipeline: {out[-500:]}")
    log(f"[launch] {out.strip().splitlines()[-1]}")


def sync_artifacts_from_remote(status: dict[str, object]) -> None:
    """Stream newly-created checkpoints and completed final models back to local disk via SSH."""
    for tag, remote_sft in [
        ("2b", "/content/runs/qwen35_2b/sft"),
        ("08b", "/content/runs/qwen35_08b/sft"),
    ]:
        if TARGET == "08b" and tag == "2b":
            continue
        if TARGET == "2b" and tag == "08b":
            continue
        latest_step = int(status.get(f"{tag}_sft_step", 0))  # type: ignore[arg-type]
        step_file = SYNC_DIR / f"{tag}_sft_ckpt.step"
        local_step = int(step_file.read_text().strip()) if step_file.exists() else 0
        if latest_step > local_step and not (SYNC_DIR / f"{tag}_sft_final.tar.gz").exists():
            ckpt_name = f"checkpoint-{latest_step}"
            log(f"[sync] Streaming {tag} {ckpt_name} -> local...")
            if ssh_download_tar(
                remote_sft, ckpt_name, SYNC_DIR / f"{tag}_sft_ckpt.tar.gz", timeout=420
            ):
                step_file.write_text(str(latest_step))
                sz = (SYNC_DIR / f"{tag}_sft_ckpt.tar.gz").stat().st_size / 1e6
                log(f"[sync] Backed up {tag} {ckpt_name} -> local ({sz:.1f} MB)")

    dones = set(status.get("dones", []))  # type: ignore[arg-type]
    for tag, run_dir in [("2b", "/content/runs/qwen35_2b"), ("08b", "/content/runs/qwen35_08b")]:
        if f"{tag}_sft.DONE" in dones and not (SYNC_DIR / f"{tag}_sft_final.tar.gz").exists():
            log(f"[sync] Streaming {tag} SFT final model -> local...")
            if ssh_download_tar(
                f"{run_dir}/sft/final", ".", SYNC_DIR / f"{tag}_sft_final.tar.gz", timeout=1200
            ):
                sz = (SYNC_DIR / f"{tag}_sft_final.tar.gz").stat().st_size / 1e6
                log(f"[sync] Downloaded {tag}_sft_final.tar.gz ({sz:.1f} MB)")

        if f"{tag}_all.DONE" in dones and not (SYNC_DIR / f"{tag}_grpo_final.tar.gz").exists():
            log(f"[sync] Streaming {tag} GRPO final model + eval outputs -> local...")
            # Stream grpo/final + eval_sft + eval_grpo in one tar call
            local_tar = SYNC_DIR / f"{tag}_grpo_final.tar.gz"
            tmp_path = local_tar.with_suffix(".gz.part")
            cmd = [
                "colab",
                "ssh",
                "-s",
                SESSION,
                "--force",
                "--",
                "tar",
                "-cf",
                "-",
                "-C",
                run_dir,
                "grpo/final",
                "eval_sft",
                "eval_grpo",
            ]
            for attempt in range(1, 4):
                try:
                    with tmp_path.open("wb") as out_f:
                        proc = subprocess.run(
                            cmd,
                            stdin=subprocess.DEVNULL,
                            stdout=out_f,
                            stderr=subprocess.PIPE,
                            timeout=1200,
                        )
                    if (
                        proc.returncode == 0
                        and tmp_path.exists()
                        and tmp_path.stat().st_size > 1024
                    ):
                        tmp_path.replace(local_tar)
                        sz = local_tar.stat().st_size / 1e6
                        log(f"[sync] Downloaded {tag}_grpo_final.tar.gz ({sz:.1f} MB)!")
                        break
                except subprocess.TimeoutExpired:
                    log(f"[sync] {tag} GRPO bundle stream attempt {attempt} timed out")
                time.sleep(3)


def run_keepalive_slice() -> tuple[bool, dict[str, object]]:
    """Keep Jupyter kernel BUSY for ~7 minutes while monitoring training every 30s."""
    code = f"""
import json, os, re, subprocess, time

def latest_ckpt(path):
    if not os.path.isdir(path):
        return 0
    steps = []
    for name in os.listdir(path):
        m = re.match(r"^checkpoint-(\\d+)$", name)
        if m:
            steps.append(int(m.group(1)))
    return max(steps) if steps else 0

def read_tail():
    p = "/content/logs/train_full.log"
    if not os.path.exists(p):
        return "", ""
    lines = open(p, errors="ignore").read().splitlines()
    last_metric = ""
    for ln in reversed(lines):
        if "'loss'" in ln or "eval_loss" in ln or "reward" in ln or "=====" in ln:
            last_metric = ln[:180]
            break
    last_bar = lines[-1][:120] if lines else ""
    return last_metric, last_bar

t_end = time.time() + {KEEPALIVE_SLICE_SEC}
status = {{}}
while True:
    gpu = subprocess.check_output(
        "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader",
        shell=True, text=True
    ).strip()
    procs = int(subprocess.check_output(
        "ps -ef | grep -E 'run_full.sh|couplet-' | grep -v grep | wc -l",
        shell=True, text=True
    ).strip())
    dones = sorted(f for f in os.listdir("/content/logs") if f.endswith(".DONE")) if os.path.exists("/content/logs") else []
    m_line, b_line = read_tail()
    status = {{
        "gpu": gpu,
        "procs": procs,
        "dones": dones,
        "2b_sft_step": latest_ckpt("/content/runs/qwen35_2b/sft"),
        "08b_sft_step": latest_ckpt("/content/runs/qwen35_08b/sft"),
        "metric": m_line,
        "tail": b_line,
    }}
    print("TICK:" + json.dumps(status, ensure_ascii=False), flush=True)
    if "pipeline.DONE" in dones or procs == 0:
        break
    if time.time() >= t_end:
        break
    time.sleep({KEEPALIVE_TICK_SEC})

print("SLICE_END:" + json.dumps(status, ensure_ascii=False), flush=True)
"""
    ok, out = colab_exec_script(code, timeout=KEEPALIVE_SLICE_SEC + 90, retries=2)
    last_status: dict[str, object] = {}
    for line in out.splitlines():
        if line.startswith("SLICE_END:") or line.startswith("TICK:"):
            try:
                last_status = json.loads(line.split(":", 1)[1])
            except Exception:
                pass
    return ok, last_status


def main() -> None:
    global SESSION, TARGET, LOG_FILE

    parser = argparse.ArgumentParser(description="Fault-tolerant Colab training supervisor")
    parser.add_argument("--session", type=str, default="couplet-train")
    parser.add_argument("--target", choices=("both", "2b", "08b"), default="both")
    parser.add_argument("--log-name", type=str, default="supervisor.log")
    args = parser.parse_args()

    SESSION = args.session
    TARGET = args.target
    LOG_FILE = SYNC_DIR / args.log_name

    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== Starting fault-tolerant Colab supervisor (session={SESSION}, target={TARGET}) ===")

    while True:
        done_2b = (SYNC_DIR / "2b_grpo_final.tar.gz").exists()
        done_08b = (SYNC_DIR / "08b_grpo_final.tar.gz").exists()
        if (
            (TARGET == "both" and done_2b and done_08b)
            or (TARGET == "2b" and done_2b)
            or (TARGET == "08b" and done_08b)
        ):
            log(f"Target '{TARGET}' already synced locally! Stopping.")
            break

        try:
            allocate_gpu()
            gpu_info = bootstrap_remote()
            restore_local_state_to_remote()
            launch_remote_pipeline(gpu_info)

            # Rolling 7-minute keepalive + checkpoint sync loop
            while True:
                ok, status = run_keepalive_slice()
                if not ok:
                    log("[warn] Keepalive slice lost connection; verifying session health...")
                    if not session_alive():
                        log(
                            "[warn] VM was reclaimed! Re-allocating & resuming from local backup..."
                        )
                        break
                    time.sleep(5)
                    continue

                log(
                    f"[tick] GPU={status.get('gpu')} procs={status.get('procs')} "
                    f"2b_ckpt={status.get('2b_sft_step')} 08b_ckpt={status.get('08b_sft_step')} "
                    f"dones={status.get('dones')} | {status.get('metric') or status.get('tail')}"
                )
                sync_artifacts_from_remote(status)

                dones = set(status.get("dones", []))  # type: ignore[arg-type]
                if "pipeline.DONE" in dones:
                    log("=== REMOTE PIPELINE COMPLETE! Finalizing sync & releasing VM ===")
                    run_cmd(["colab", "stop", "-s", SESSION], timeout=30)
                    log("SUPERVISOR_ALL_DONE")
                    return

                if int(status.get("procs", 0)) == 0:  # type: ignore[arg-type]
                    # Process exited without pipeline.DONE -> fetch error tail and inspect!
                    _, err_out = colab_exec_script(
                        "print('\\n'.join(open('/content/logs/train_full.log').read().splitlines()[-60:]))",
                        timeout=30,
                    )
                    log(f"[ERROR] Remote pipeline exited prematurely!\n{err_out}")
                    # Dump error marker and stop VM so we don't burn CU while waiting for intervention
                    (SYNC_DIR / "CRITICAL_ERROR.txt").write_text(err_out, encoding="utf-8")
                    run_cmd(["colab", "stop", "-s", SESSION], timeout=30)
                    sys.exit(2)

        except Exception as exc:  # noqa: BLE001
            log(f"[exception] {type(exc).__name__}: {exc}")
            time.sleep(30)


if __name__ == "__main__":
    main()
