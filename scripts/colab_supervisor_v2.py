#!/usr/bin/env python3
# ruff: noqa: E501
"""Fault-tolerant Colab v2 training supervisor for couplet-qwen (Qwen3.5-2B v2).

Continues cleanly from v1's converged Stage-1 SFT (`artifacts/colab_sync/2b_sft_final.tar.gz`)
into Stage 1.5 v2 Continual SFT (balanced classical replay + flipped ping->ze + repeat/long +
Token-Split Self-Distilled XX的/的XX modern pairs + BPE-dropout) and Stage 2 v2 GRPO
(`--reward-version v2`, 1,000 steps), syncing all v2 artifacts cleanly to `artifacts/colab_sync/v2/`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SESSION = "couplet-v2"
V1_HF_REPO = "ieuze/couplet-qwen3.5-2b-v1-sft-base"
COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
REPO_DIR = Path(__file__).resolve().parent.parent
V1_SYNC_DIR = REPO_DIR / "artifacts" / "colab_sync"
SYNC_DIR = V1_SYNC_DIR / "v2"
LOG_FILE = SYNC_DIR / "supervisor_v2.log"

KEEPALIVE_SLICE_SEC = 420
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
            out += exc.stdout.decode(errors="ignore") if isinstance(exc.stdout, bytes) else exc.stdout
        if exc.stderr:
            out += exc.stderr.decode(errors="ignore") if isinstance(exc.stderr, bytes) else exc.stderr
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
        out = ""
        for attempt in range(1, retries + 1):
            cmd = [COLAB_BIN, "exec", "-s", SESSION, "--timeout", str(max(25, timeout - 15))]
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


def ssh_download_tar(remote_cwd: str, target_rel: str, local_tar: Path, timeout: int = 1200) -> bool:
    local_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_tar.with_suffix(local_tar.suffix + ".part")
    cmd = [
        COLAB_BIN,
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
            log(f"ssh_download_tar {remote_cwd}/{target_rel} attempt {attempt} rc={proc.returncode}: {err}")
        except subprocess.TimeoutExpired:
            log(f"ssh_download_tar {remote_cwd}/{target_rel} attempt {attempt} timed out ({timeout}s)")
        time.sleep(3)
    return False


def ssh_upload_tar(
    local_tar: Path, remote_dest_dir: str, done_flag: str | None = None, timeout: int = 1200
) -> bool:
    tail = f" && touch {done_flag}" if done_flag else ""
    remote_cmd = f"mkdir -p /content/logs {remote_dest_dir} && tar -xf - -C {remote_dest_dir}{tail}"
    cmd = [COLAB_BIN, "ssh", "-s", SESSION, "--force", "--", "bash", "-lc", remote_cmd]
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
            log(f"ssh_upload_tar {local_tar.name} attempt {attempt} rc={proc.returncode}: {err}")
        except subprocess.TimeoutExpired:
            log(f"ssh_upload_tar {local_tar.name} attempt {attempt} timed out ({timeout}s)")
        time.sleep(3)
    return False


def session_alive() -> bool:
    rc, out = run_cmd([COLAB_BIN, "sessions"], timeout=30)
    return rc == 0 and f"[{SESSION}]" in out


def cleanup_stray_sessions() -> None:
    rc, out = run_cmd([COLAB_BIN, "sessions"], timeout=30)
    if rc != 0:
        return
    for line in out.splitlines():
        if line.startswith("[?] "):
            endpoint = line.split()[1]
            log(f"Stopping stray unnamed Colab session: {endpoint}")
            run_cmd([COLAB_BIN, "stop", "-s", endpoint], timeout=30)


def allocate_gpu() -> str:
    if session_alive():
        log(f"Reusing existing live session '{SESSION}'")
        return "EXISTING"

    attempt = 0
    while True:
        attempt += 1
        candidates = (
            [("H100", 20), ("A100", 20), ("G4", 20), ("L4", 25), ("T4", 55)]
            if attempt % 4 == 1
            else [("A100", 15), ("L4", 25), ("T4", 55)]
        )
        for gpu, t_sec in candidates:
            log(f"[alloc #{attempt}] Trying Colab GPU={gpu} (timeout={t_sec}s)...")
            rc, _ = run_cmd([COLAB_BIN, "start", "-s", SESSION, "--gpu", gpu], timeout=t_sec)
            if rc == 0 or session_alive():
                log(f"[alloc] SUCCESS! Allocated {gpu} as '{SESSION}'")
                cleanup_stray_sessions()
                return gpu
            log(f"[alloc] {gpu} unavailable (rc={rc})")

        log("[alloc] All GPUs returned 503/timeout; sleeping 60s before next retry...")
        time.sleep(60)


def get_gh_token() -> str:
    rc, out = run_cmd(["gh", "auth", "token"], timeout=15)
    if rc != 0 or not out.strip():
        raise RuntimeError("Failed to get GitHub token from `gh auth token`")
    return out.strip()


def get_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cache_tok = Path.home() / ".cache" / "huggingface" / "token"
    if cache_tok.exists():
        tok = cache_tok.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


def bootstrap_remote() -> dict[str, object]:
    gh_tok = get_gh_token()
    code = r"""
import json, os, subprocess, torch

def sh(cmd, cwd=None):
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)

tok = os.environ["GH_TOKEN"]
if not os.path.exists("/content/couplet-qwen"):
    sh(f"git clone --depth 1 https://x-access-token:{tok}@github.com/ieuze/couplet.git /content/couplet-qwen")
else:
    sh("git fetch origin && git reset --hard origin/main", cwd="/content/couplet-qwen")

if not os.path.exists("/content/.deps_ready"):
    sh("pip install -q uv")
    sh("uv pip install --system -q --upgrade transformers peft trl accelerate datasets safetensors pypinyin pydantic httpx tabulate")
    sh("uv pip install --system -q --no-deps -e /content/couplet-qwen")
    open("/content/.deps_ready", "w").close()
else:
    sh("uv pip install --system -q --no-deps -e /content/couplet-qwen")

if not os.path.exists("/content/couplet-qwen/data/processed/train_clean.jsonl"):
    sh("couplet-prepare --output-dir /content/couplet-qwen/data/processed", cwd="/content/couplet-qwen")

if not os.path.exists("/content/couplet-qwen/data/processed/train_v2_sft.jsonl"):
    sh("couplet-prepare-v2 --output-dir /content/couplet-qwen/data/processed", cwd="/content/couplet-qwen")

cap = torch.cuda.get_device_capability()
name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
print("GPU_INFO_JSON:" + json.dumps({"name": name, "cap": list(cap), "vram_gb": vram_gb}), flush=True)
"""
    ok, out = colab_exec_script(code, timeout=420, retries=3, env_vars={"GH_TOKEN": gh_tok})
    if not ok:
        raise RuntimeError(f"Bootstrap failed:\n{out[-1000:]}")
    for line in out.splitlines():
        if line.startswith("GPU_INFO_JSON:"):
            info = json.loads(line.split("GPU_INFO_JSON:", 1)[1])
            log(f"[bootstrap] Ready: {info}")
            return info
    raise RuntimeError(f"Bootstrap did not report GPU_INFO_JSON:\n{out[-800:]}")


def restore_local_state_to_remote() -> None:
    """Restore v1 SFT base checkpoint + any existing v2 checkpoints onto the VM."""
    # Check what already exists remotely so we don't re-upload on reconnect
    ok, out = colab_exec_script(
        "import os; p='/content/runs/qwen35_2b_v1_sft/final/model.safetensors'; "
        "v1_ok = os.path.exists(p) and os.path.getsize(p) > 3_000_000_000; "
        "v2_done = os.path.exists('/content/logs/2b_v2_sft.DONE'); "
        "print(f'STATE: v1_ok={v1_ok} v2_done={v2_done}')",
        timeout=45,
    )
    existing = out if ok else ""

    v1_sft_tar = V1_SYNC_DIR / "2b_sft_final.tar.gz"
    need_v1_base = (
        not (SYNC_DIR / "2b_v2_sft_final.tar.gz").exists()
        and "v1_ok=True" not in existing
    )
    if need_v1_base:
        pulled_from_hf = False
        hf_tok = get_hf_token() if V1_HF_REPO else None
        if V1_HF_REPO and hf_tok:
            log(f"[restore] Pulling v1 SFT base from HF repo '{V1_HF_REPO}' -> /content/runs/qwen35_2b_v1_sft/final")
            hf_code = r"""
import os, time
from huggingface_hub import snapshot_download

t0 = time.time()
dest = "/content/runs/qwen35_2b_v1_sft/final"
os.makedirs(dest, exist_ok=True)
snapshot_download(
    repo_id=os.environ["V1_HF_REPO"],
    local_dir=dest,
    token=os.environ["HF_TOKEN"],
)
model_file = os.path.join(dest, "model.safetensors")
size_mb = os.path.getsize(model_file) / 1e6
assert size_mb > 3000.0, f"Unexpected model.safetensors size: {size_mb:.1f} MB"
print(f"HF_PULL_OK: {size_mb:.1f} MB in {time.time() - t0:.1f}s", flush=True)
"""
            ok_hf, out_hf = colab_exec_script(
                hf_code,
                timeout=300,
                retries=2,
                env_vars={"HF_TOKEN": hf_tok, "V1_HF_REPO": V1_HF_REPO},
            )
            if ok_hf and "HF_PULL_OK:" in out_hf:
                summary = [ln for ln in out_hf.splitlines() if "HF_PULL_OK:" in ln][-1]
                log(f"[restore] {summary}")
                pulled_from_hf = True
            else:
                log("[restore] HF Hub pull failed; falling back to SSH tar upload.")

        if not pulled_from_hf:
            if not v1_sft_tar.exists():
                raise RuntimeError(f"v1 SFT base unavailable from HF and missing locally at {v1_sft_tar}")
            log(f"[restore] Streaming v1 SFT base ({v1_sft_tar.stat().st_size / 1e6:.1f} MB) -> /content/runs/qwen35_2b_v1_sft/final")
            if not ssh_upload_tar(v1_sft_tar, "/content/runs/qwen35_2b_v1_sft/final"):
                raise RuntimeError("Failed to upload v1 SFT base checkpoint")
            log("[restore] Uploaded v1 SFT base cleanly.")

    if (SYNC_DIR / "2b_v2_sft_final.tar.gz").exists() and "v2_done=True" not in existing:
        tar = SYNC_DIR / "2b_v2_sft_final.tar.gz"
        log(f"[restore] Streaming v2 SFT final ({tar.stat().st_size / 1e6:.1f} MB) -> /content/runs/qwen35_2b_v2/sft/final")
        if not ssh_upload_tar(tar, "/content/runs/qwen35_2b_v2/sft/final", done_flag="/content/logs/2b_v2_sft.DONE"):
            raise RuntimeError("Failed to upload v2 SFT final")
    elif (SYNC_DIR / "2b_v2_sft_ckpt.tar.gz").exists() and not (SYNC_DIR / "2b_v2_sft_final.tar.gz").exists():
        tar = SYNC_DIR / "2b_v2_sft_ckpt.tar.gz"
        log(f"[restore] Streaming v2 SFT ckpt ({tar.stat().st_size / 1e6:.1f} MB) -> /content/runs/qwen35_2b_v2/sft")
        if not ssh_upload_tar(tar, "/content/runs/qwen35_2b_v2/sft"):
            raise RuntimeError("Failed to upload v2 SFT ckpt")


def launch_remote_pipeline(gpu_info: dict[str, object]) -> None:
    cap_major = int(gpu_info["cap"][0])  # type: ignore[index]
    vram_gb = float(gpu_info["vram_gb"])  # type: ignore[arg-type]

    if cap_major >= 8 and vram_gb >= 36:
        # A100 / H100 / G4: full BF16 continual SFT (also updates embed_tokens!) + G=8 GRPO
        sft_args = "--mode full --batch-size 64 --eval-batch-size 128 --grad-accum 2 --max-length 96 --save-steps 500 --lr 8e-6"
        grpo_args = "--batch-size 16 --grad-accum 2 --num-generations 8"
    elif cap_major >= 8 and vram_gb >= 20:
        # L4 (23GB): BF16 high-rank LoRA continual SFT + G=4 GRPO
        sft_args = "--mode lora --lora-r 64 --lora-alpha 128 --batch-size 32 --eval-batch-size 64 --grad-accum 4 --max-length 96 --save-steps 400 --lr 6e-5"
        grpo_args = "--batch-size 8 --grad-accum 2 --num-generations 4 --grad-checkpointing"
    else:
        # T4 (15GB): FP16 AMP LoRA continual SFT + G=4 GRPO
        sft_args = "--mode lora --lora-r 64 --lora-alpha 128 --batch-size 16 --eval-batch-size 32 --grad-accum 8 --max-length 96 --save-steps 300 --lr 6e-5"
        grpo_args = "--batch-size 4 --grad-accum 4 --num-generations 4 --grad-checkpointing"

    remote_sh = f"""#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_TELEMETRY=1

cd /content/couplet-qwen
mkdir -p /content/logs /content/runs/qwen35_2b_v2

BASE_MODEL="/content/runs/qwen35_2b_v1_sft/final"
if [[ ! -f "${{BASE_MODEL}}/model.safetensors" ]]; then
  echo "ERROR: v1 SFT base checkpoint missing at ${{BASE_MODEL}}" >&2
  exit 1
fi

if [[ ! -f /content/logs/2b_v2_sft.DONE ]]; then
  echo "================ [2B v2] STAGE 1.5: CONTINUAL SFT $(date -u) ================"
  couplet-sft \\
    --model-id "${{BASE_MODEL}}" \\
    --train-file data/processed/train_v2_sft.jsonl \\
    --val-file data/processed/val_classical.jsonl \\
    --modern-preview-file data/test_de_bpe.jsonl \\
    --output-dir /content/runs/qwen35_2b_v2/sft \\
    --epochs 1.0 --eval-fraction 0.25 \\
    --char-split-prob 0.15 \\
    --resume-from-checkpoint auto \\
    {sft_args}
  touch /content/logs/2b_v2_sft.DONE
fi

if [[ ! -f /content/runs/qwen35_2b_v2/eval_sft/metrics.json ]]; then
  echo "================ [2B v2] STAGE 1.5 EVAL $(date -u) ================"
  couplet-eval \\
    --backend hf --model-path /content/runs/qwen35_2b_v2/sft/final \\
    --model-name qwen35-2b-v2-sft \\
    --classical-file data/processed/test_classical.jsonl --classical-limit 400 \\
    --modern-file data/test_modern.jsonl \\
    --de-bpe-file data/test_de_bpe.jsonl \\
    --output-dir /content/runs/qwen35_2b_v2/eval_sft
fi

if [[ ! -f /content/logs/2b_v2_grpo.DONE ]]; then
  echo "================ [2B v2] STAGE 2: VERIFIABLE GRPO v2 $(date -u) ================"
  couplet-grpo \\
    --model-path /content/runs/qwen35_2b_v2/sft/final \\
    --prompts-file data/processed/grpo_prompts_v2.jsonl \\
    --reward-version v2 \\
    --output-dir /content/runs/qwen35_2b_v2/grpo \\
    --max-samples 16000 --max-steps 1000 \\
    --beta 0.04 --lr 1e-5 \\
    {grpo_args}
  touch /content/logs/2b_v2_grpo.DONE
fi

echo "================ [2B v2] STAGE 2 EVAL $(date -u) ================"
couplet-eval \\
  --backend hf --model-path /content/runs/qwen35_2b_v2/grpo/final \\
  --model-name qwen35-2b-v2-grpo \\
  --classical-file data/processed/test_classical.jsonl --classical-limit 2000 \\
  --modern-file data/test_modern.jsonl \\
  --de-bpe-file data/test_de_bpe.jsonl \\
  --output-dir /content/runs/qwen35_2b_v2/eval_grpo

touch /content/logs/2b_v2_all.DONE
touch /content/logs/pipeline_v2.DONE
echo "================ [2B v2] PIPELINE COMPLETE $(date -u) ================"
"""
    launch_code = f"""
import os, subprocess
os.makedirs("/content/logs", exist_ok=True)
running = subprocess.check_output("ps -ef | grep 'run_v2.sh' | grep -v grep | wc -l", shell=True, text=True).strip()
if int(running) > 0:
    print("ALREADY_RUNNING", flush=True)
else:
    with open("/content/logs/run_v2.sh", "w") as f:
        f.write({remote_sh!r})
    os.chmod("/content/logs/run_v2.sh", 0o755)
    with open("/content/logs/train_v2.log", "a") as lf:
        p = subprocess.Popen(
            ["nohup", "bash", "/content/logs/run_v2.sh"],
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
        raise RuntimeError(f"Failed to launch remote v2 pipeline: {out[-500:]}")
    log(f"[launch] {out.strip().splitlines()[-1]}")


def sync_artifacts_from_remote(status: dict[str, object]) -> None:
    latest_step = int(status.get("sft_step", 0))  # type: ignore[arg-type]
    step_file = SYNC_DIR / "2b_v2_sft_ckpt.step"
    local_step = int(step_file.read_text().strip()) if step_file.exists() else 0
    if latest_step > local_step and not (SYNC_DIR / "2b_v2_sft_final.tar.gz").exists():
        ckpt_name = f"checkpoint-{latest_step}"
        log(f"[sync] Streaming v2 {ckpt_name} -> local...")
        if ssh_download_tar(
            "/content/runs/qwen35_2b_v2/sft", ckpt_name, SYNC_DIR / "2b_v2_sft_ckpt.tar.gz", timeout=600
        ):
            step_file.write_text(str(latest_step))
            sz = (SYNC_DIR / "2b_v2_sft_ckpt.tar.gz").stat().st_size / 1e6
            log(f"[sync] Backed up v2 {ckpt_name} ({sz:.1f} MB)")

    dones = set(status.get("dones", []))  # type: ignore[arg-type]
    if "2b_v2_sft.DONE" in dones and not (SYNC_DIR / "2b_v2_sft_final.tar.gz").exists():
        log("[sync] Streaming v2 SFT final model -> local...")
        if ssh_download_tar(
            "/content/runs/qwen35_2b_v2/sft/final", ".", SYNC_DIR / "2b_v2_sft_final.tar.gz", timeout=1500
        ):
            sz = (SYNC_DIR / "2b_v2_sft_final.tar.gz").stat().st_size / 1e6
            log(f"[sync] Downloaded 2b_v2_sft_final.tar.gz ({sz:.1f} MB)")

    if "2b_v2_all.DONE" in dones and not (SYNC_DIR / "2b_v2_grpo_final.tar.gz").exists():
        log("[sync] Streaming v2 GRPO final model + eval outputs -> local...")
        local_tar = SYNC_DIR / "2b_v2_grpo_final.tar.gz"
        tmp_path = local_tar.with_suffix(".gz.part")
        cmd = [
            COLAB_BIN,
            "ssh",
            "-s",
            SESSION,
            "--force",
            "--",
            "tar",
            "-cf",
            "-",
            "-C",
            "/content/runs/qwen35_2b_v2",
            "grpo/final",
            "eval_sft",
            "eval_grpo",
        ]
        for attempt in range(1, 4):
            try:
                with tmp_path.open("wb") as out_f:
                    proc = subprocess.run(
                        cmd, stdin=subprocess.DEVNULL, stdout=out_f, stderr=subprocess.PIPE, timeout=1500
                    )
                if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 1024:
                    tmp_path.replace(local_tar)
                    sz = local_tar.stat().st_size / 1e6
                    log(f"[sync] Downloaded 2b_v2_grpo_final.tar.gz ({sz:.1f} MB)!")
                    break
            except subprocess.TimeoutExpired:
                log(f"[sync] v2 GRPO bundle stream attempt {attempt} timed out")
            time.sleep(3)


def run_keepalive_slice() -> tuple[bool, dict[str, object]]:
    code = f"""
import json, os, re, subprocess, time

def latest_ckpt(path):
    if not os.path.isdir(path):
        return 0
    steps = [int(m.group(1)) for name in os.listdir(path) if (m := re.match(r"^checkpoint-(\\d+)$", name))]
    return max(steps) if steps else 0

def read_tail():
    p = "/content/logs/train_v2.log"
    if not os.path.exists(p):
        return "", ""
    lines = open(p, errors="ignore").read().splitlines()
    last_metric = ""
    for ln in reversed(lines):
        if "'loss'" in ln or "eval_loss" in ln or "reward" in ln or "=====" in ln or "没有名字的怪物" in ln:
            last_metric = ln[:200]
            break
    last_bar = lines[-1][:140] if lines else ""
    return last_metric, last_bar

t_end = time.time() + {KEEPALIVE_SLICE_SEC}
status = {{}}
while True:
    gpu = subprocess.check_output(
        "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader",
        shell=True, text=True
    ).strip()
    procs = int(subprocess.check_output(
        "ps -ef | grep -E 'run_v2.sh|couplet-' | grep -v grep | wc -l",
        shell=True, text=True
    ).strip())
    dones = sorted(f for f in os.listdir("/content/logs") if f.endswith(".DONE")) if os.path.exists("/content/logs") else []
    m_line, b_line = read_tail()
    status = {{
        "gpu": gpu,
        "procs": procs,
        "dones": dones,
        "sft_step": latest_ckpt("/content/runs/qwen35_2b_v2/sft"),
        "grpo_step": latest_ckpt("/content/runs/qwen35_2b_v2/grpo"),
        "metric": m_line,
        "tail": b_line,
    }}
    print("TICK:" + json.dumps(status, ensure_ascii=False), flush=True)
    if "pipeline_v2.DONE" in dones or procs == 0:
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
    global SESSION, LOG_FILE, V1_HF_REPO

    parser = argparse.ArgumentParser(description="Fault-tolerant Colab v2 training supervisor")
    parser.add_argument("--session", type=str, default="couplet-v2")
    parser.add_argument("--log-name", type=str, default="supervisor_v2.log")
    parser.add_argument(
        "--v1-hf-repo",
        type=str,
        default=V1_HF_REPO,
        help="Private HF repo with v1 Stage-1 SFT base for fast Colab pull (empty to force SSH)",
    )
    args = parser.parse_args()

    SESSION = args.session
    V1_HF_REPO = args.v1_hf_repo.strip()
    LOG_FILE = SYNC_DIR / args.log_name
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== Starting fault-tolerant Colab v2 supervisor (session={SESSION}, v1_hf_repo={V1_HF_REPO or 'SSH'}) ===")

    while True:
        if (SYNC_DIR / "2b_v2_grpo_final.tar.gz").exists():
            log("2B v2 GRPO final already synced locally! Stopping.")
            break

        try:
            allocate_gpu()
            gpu_info = bootstrap_remote()
            restore_local_state_to_remote()
            launch_remote_pipeline(gpu_info)

            while True:
                ok, status = run_keepalive_slice()
                if not ok:
                    log("[warn] Keepalive slice lost connection; verifying session health...")
                    if not session_alive():
                        log("[warn] VM reclaimed! Re-allocating & resuming from local backup...")
                        break
                    time.sleep(5)
                    continue

                log(
                    f"[tick] GPU={status.get('gpu')} procs={status.get('procs')} "
                    f"sft_ckpt={status.get('sft_step')} grpo_ckpt={status.get('grpo_step')} "
                    f"dones={status.get('dones')} | {status.get('metric') or status.get('tail')}"
                )
                sync_artifacts_from_remote(status)

                dones = set(status.get("dones", []))  # type: ignore[arg-type]
                if "pipeline_v2.DONE" in dones:
                    log("=== v2 REMOTE PIPELINE COMPLETE! Releasing VM ===")
                    run_cmd([COLAB_BIN, "stop", "-s", SESSION], timeout=30)
                    log("SUPERVISOR_V2_ALL_DONE")
                    return

                if int(status.get("procs", 0)) == 0:  # type: ignore[arg-type]
                    _, err_out = colab_exec_script(
                        "print('\\n'.join(open('/content/logs/train_v2.log').read().splitlines()[-60:]))",
                        timeout=30,
                    )
                    log(f"[ERROR] Remote v2 pipeline exited prematurely!\n{err_out}")
                    (SYNC_DIR / "CRITICAL_ERROR.txt").write_text(err_out, encoding="utf-8")
                    run_cmd([COLAB_BIN, "stop", "-s", SESSION], timeout=30)
                    sys.exit(2)

        except Exception as exc:  # noqa: BLE001
            log(f"[exception] {type(exc).__name__}: {exc}")
            time.sleep(30)


if __name__ == "__main__":
    main()
