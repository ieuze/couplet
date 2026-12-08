#!/usr/bin/env python3
"""Upload BF16 Qwen3.5-2B model and deploy free HF Gradio ZeroGPU Space."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

import httpx
from huggingface_hub import HfApi, get_token

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_token(token_file: str | None) -> str:
    if token_file:
        tok = Path(token_file).read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = (os.environ.get("HF_TOKEN") or get_token() or "").strip()
    if not tok:
        raise SystemExit("ERROR: Provide --token-file, set HF_TOKEN, or run `hf auth login`.")
    return tok


def upload_bf16_model(api: HfApi, repo_id: str, model_dir: Path, private: bool) -> None:
    print(f"[hf] Ensuring BF16 model repo {repo_id} (private={private})...", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hf_bf16_stage_") as tmp:
        stage = Path(tmp)
        shutil.copy2(REPO_ROOT / "deploy" / "hf" / "MODEL_CARD_2B_BF16.md", stage / "README.md")
        shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")
        for p in sorted(model_dir.iterdir()):
            if p.is_file():
                os.symlink(p.resolve(), stage / p.name)
                print(f"  + staged {p.name} ({p.stat().st_size / (1024**2):.1f} MiB)", flush=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload text-only Qwen3.5-2B GRPO BF16 weights (AGPL-3.0)",
        )
    print(f"[hf] BF16 model repo ready: https://huggingface.co/{repo_id}", flush=True)


def deploy_zerogpu_space(
    api: HfApi,
    space_id: str,
    model_repo_id: str,
    private: bool,
    token: str,
) -> str:
    print(f"[hf] Ensuring ZeroGPU Gradio Space {space_id} (private={private})...", flush=True)
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="zero-a10g",
        private=private,
        exist_ok=True,
    )
    api.add_space_variable(repo_id=space_id, key="MODEL_HF_REPO", value=model_repo_id)
    if private:
        api.add_space_secret(repo_id=space_id, key="HF_TOKEN", value=token)

    with tempfile.TemporaryDirectory(prefix="hf_gradio_stage_") as tmp:
        stage = Path(tmp)
        gradio_dir = REPO_ROOT / "deploy" / "hf_gradio"
        for fname in ("README.md", "requirements.txt", "app.py"):
            shutil.copy2(gradio_dir / fname, stage / fname)
        shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")
        shutil.copytree(
            REPO_ROOT / "src",
            stage / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        print(f"[hf] Uploading Gradio ZeroGPU bundle -> {space_id}...", flush=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy Qwen3.5-2B GRPO Gradio ZeroGPU app",
        )

    owner, name = space_id.split("/", 1)
    slug = f"{owner.lower().replace('_', '-')}-{name.lower().replace('_', '-')}"
    direct_host = f"https://{slug}.hf.space"
    print(f"[hf] Space URL:  https://huggingface.co/spaces/{space_id}", flush=True)
    print(f"[hf] Direct URL: {direct_host}", flush=True)
    return direct_host


def wait_and_verify(
    api: HfApi, space_id: str, direct_host: str, token: str, timeout_s: int
) -> None:
    print(f"[hf] Waiting up to {timeout_s}s for Space RUNNING...", flush=True)
    deadline = time.time() + timeout_s
    last_stage = None
    while time.time() < deadline:
        rt = api.get_space_runtime(repo_id=space_id)
        if rt.stage != last_stage:
            print(f"  [runtime] stage={rt.stage} hardware={rt.hardware}", flush=True)
            last_stage = rt.stage
        if rt.stage == "RUNNING":
            break
        if rt.stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            raise RuntimeError(f"Space entered error stage: {rt.stage}")
        time.sleep(10)
    else:
        raise TimeoutError(f"Space did not reach RUNNING within {timeout_s}s (last={last_stage})")

    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        page = client.get(direct_host, headers=headers)
        print(f"[verify] GET {direct_host} -> HTTP {page.status_code}", flush=True)
        # Call Gradio 5 /gradio_api/call/couplet endpoint
        for upper in ("春风又绿江南岸", "模型微调梯度爆炸", "开源模型型模源开"):
            r1 = client.post(
                f"{direct_host}/gradio_api/call/couplet",
                json={"data": [upper, False]},
                headers=headers,
            )
            r1.raise_for_status()
            event_id = r1.json()["event_id"]
            r2 = client.get(
                f"{direct_host}/gradio_api/call/couplet/{event_id}",
                headers=headers,
            )
            r2.raise_for_status()
            print(f"[verify] {upper} -> {r2.text.strip().splitlines()[-1][:240]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy BF16 model & ZeroGPU Gradio Space to HF")
    parser.add_argument("--token-file", type=str, default=None)
    parser.add_argument("--namespace", type=str, default=None)
    parser.add_argument("--space-name", type=str, default="couplet")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--skip-model-upload", action="store_true")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "models" / "qwen35_2b_v2" / "grpo" / "final",
    )
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--wait-timeout", type=int, default=900)
    args = parser.parse_args()

    token = _read_token(args.token_file)
    api = HfApi(token=token)
    me = api.whoami()
    ns = args.namespace or me["name"]
    private = not args.public
    print(f"[hf] Authenticated as '{me['name']}' (ns='{ns}', private={private})", flush=True)

    model_repo = f"{ns}/couplet-qwen3.5-2b"
    if not args.skip_model_upload:
        upload_bf16_model(
            api=api,
            repo_id=model_repo,
            model_dir=args.model_dir,
            private=private,
        )

    space_id = f"{ns}/{args.space_name}"
    direct_host = deploy_zerogpu_space(
        api=api,
        space_id=space_id,
        model_repo_id=model_repo,
        private=private,
        token=token,
    )

    if args.wait:
        wait_and_verify(api, space_id, direct_host, token, timeout_s=args.wait_timeout)


if __name__ == "__main__":
    main()
