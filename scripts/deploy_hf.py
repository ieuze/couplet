#!/usr/bin/env python3
"""Deploy couplet GGUF weights and Docker Space to HuggingFace Hub.

Reads the HF write token from `--token-file` or `HF_TOKEN` env var without ever
printing it. Defaults to creating PRIVATE repos/Space so you can verify live
before flipping to public.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

import httpx
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_token(token_file: str | None) -> str:
    if token_file:
        tok = Path(token_file).read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise SystemExit("ERROR: Provide --token-file or set HF_TOKEN.")
    return tok


def upload_model_repo(
    api: HfApi,
    repo_id: str,
    gguf_dir: Path,
    model_card: Path,
    private: bool,
    include_q8: bool = True,
) -> None:
    print(f"[hf] Ensuring model repo {repo_id} (private={private})...")
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hf_model_stage_") as tmp:
        stage = Path(tmp)
        shutil.copy2(model_card, stage / "README.md")
        shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")
        patterns = ["*q4_k_m.gguf"]
        if include_q8:
            patterns.append("*q8_0.gguf")
        copied = 0
        for pat in patterns:
            for p in sorted(gguf_dir.glob(pat)):
                os.symlink(p.resolve(), stage / p.name)
                copied += 1
                print(f"  + staged {p.name} ({p.stat().st_size / (1024**2):.1f} MiB)")
        if copied == 0:
            raise RuntimeError(f"No GGUF files found in {gguf_dir}")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload imatrix GGUF weights and AGPL-3.0 model card",
        )
    print(f"[hf] Model repo ready: https://huggingface.co/{repo_id}")


def deploy_space(
    api: HfApi,
    space_id: str,
    model_repo_id: str,
    model_filename: str,
    model_name: str,
    private: bool,
    token: str,
) -> str:
    print(f"[hf] Ensuring Docker Space {space_id} (private={private}, cpu-basic)...")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        space_hardware="cpu-basic",
        private=private,
        exist_ok=True,
    )

    # Configure Space environment variables (and secret HF_TOKEN if pulling a private model)
    variables = {
        "MODEL_HF_REPO": model_repo_id,
        "MODEL_HF_FILE": model_filename,
        "COUPLET_MODEL_NAME": model_name,
        "LLAMA_THREADS": "2",
        "LLAMA_PARALLEL": "2",
        "LLAMA_CTX_SIZE": "512",
    }
    for k, v in variables.items():
        api.add_space_variable(repo_id=space_id, key=k, value=v)
    if private:
        api.add_space_secret(repo_id=space_id, key="HF_TOKEN", value=token)

    with tempfile.TemporaryDirectory(prefix="hf_space_stage_") as tmp:
        stage = Path(tmp)
        shutil.copy2(REPO_ROOT / "server" / "Dockerfile", stage / "Dockerfile")
        shutil.copy2(REPO_ROOT / "deploy" / "hf" / "SPACE_README.md", stage / "README.md")
        shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")
        shutil.copy2(REPO_ROOT / "pyproject.toml", stage / "pyproject.toml")
        shutil.copytree(
            REPO_ROOT / "src",
            stage / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(
            REPO_ROOT / "server",
            stage / "server",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(REPO_ROOT / "web" / "public", stage / "web" / "public")

        print(f"[hf] Uploading Space source bundle -> {space_id}...")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy couplet Docker Space (llama.cpp AVX2 + FastAPI + Web UI)",
            delete_patterns=["*.py", "*.sh", "*.html", "*.css", "*.js", "Dockerfile"],
        )

    owner, name = space_id.split("/", 1)
    slug = f"{owner.lower().replace('_', '-')}-{name.lower().replace('_', '-')}"
    direct_host = f"https://{slug}.hf.space"
    print(f"[hf] Space uploaded: https://huggingface.co/spaces/{space_id}")
    print(f"[hf] Direct URL:     {direct_host}")
    return direct_host


def wait_for_space(api: HfApi, space_id: str, direct_host: str, token: str, timeout_s: int) -> None:
    print(f"[hf] Waiting up to {timeout_s}s for Space build & startup...")
    deadline = time.time() + timeout_s
    last_stage = None
    while time.time() < deadline:
        rt = api.get_space_runtime(repo_id=space_id)
        if rt.stage != last_stage:
            print(f"  [runtime] stage={rt.stage} hardware={rt.hardware}")
            last_stage = rt.stage
        if rt.stage == "RUNNING":
            break
        if rt.stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            raise RuntimeError(f"Space entered terminal error stage: {rt.stage}")
        time.sleep(10)
    else:
        raise TimeoutError(f"Space did not reach RUNNING within {timeout_s}s (last={last_stage})")

    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for _ in range(12):
            r = client.get(f"{direct_host}/health", headers=headers)
            if r.status_code == 200 and r.json().get("status") == "ok":
                print(f"[verify] /health -> {r.json()}")
                break
            time.sleep(5)
        else:
            msg = f"Space /health failed (last={r.status_code} {r.text[:200]})"
            raise RuntimeError(msg)

        for upper in ("春风又绿江南岸", "模型微调梯度爆炸", "开源模型型模源开"):
            resp = client.post(
                f"{direct_host}/api/couplet",
                json={"upper": upper, "reroll": False},
                headers=headers,
            )
            resp.raise_for_status()
            d = resp.json()
            print(
                f"[verify] {upper} -> {d['lower']} "
                f"(strict={d['checks']['strict_pass']}, {d['latency_ms']}ms)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy couplet GGUFs and Docker Space to HF")
    parser.add_argument("--token-file", type=str, default=None)
    parser.add_argument("--namespace", type=str, default=None, help="HF user/org (default: whoami)")
    parser.add_argument("--space-name", type=str, default="couplet")
    parser.add_argument("--public", action="store_true", help="Create public repos/Space")
    parser.add_argument("--skip-08b", action="store_true", help="Skip 0.8B GGUF model repo")
    parser.add_argument("--skip-q8", action="store_true", help="Only upload Q4_K_M GGUF")
    parser.add_argument("--wait", action="store_true", help="Wait for RUNNING & run live checks")
    parser.add_argument("--wait-timeout", type=int, default=900)
    args = parser.parse_args()

    token = _read_token(args.token_file)
    api = HfApi(token=token)
    me = api.whoami()
    ns = args.namespace or me["name"]
    private = not args.public
    print(f"[hf] Authenticated as '{me['name']}' (target namespace='{ns}', private={private})")

    repo_2b = f"{ns}/couplet-qwen3.5-2b-gguf"
    # 1. Upload 2B Q4_K_M first so the Docker Space can start building & downloading right away.
    upload_model_repo(
        api=api,
        repo_id=repo_2b,
        gguf_dir=REPO_ROOT / "artifacts" / "gguf" / "qwen35_2b_grpo",
        model_card=REPO_ROOT / "deploy" / "hf" / "MODEL_CARD_2B.md",
        private=private,
        include_q8=False,
    )

    # 2. Deploy Docker Space immediately so cloud build runs in parallel with remaining uploads.
    space_id = f"{ns}/{args.space_name}"
    direct_host = deploy_space(
        api=api,
        space_id=space_id,
        model_repo_id=repo_2b,
        model_filename="couplet-qwen3.5-2b-q4_k_m.gguf",
        model_name="couplet-qwen3.5-2b-q4_k_m",
        private=private,
        token=token,
    )

    # 3. Upload 2B Q8_0 and 0.8B GGUF repo while the Space builds in the background.
    if not args.skip_q8:
        q8_2b = REPO_ROOT / "artifacts" / "gguf" / "qwen35_2b_grpo" / "couplet-qwen3.5-2b-q8_0.gguf"
        if q8_2b.exists():
            print(f"[hf] Uploading {q8_2b.name} -> {repo_2b}...")
            api.upload_file(
                path_or_fileobj=str(q8_2b),
                path_in_repo=q8_2b.name,
                repo_id=repo_2b,
                repo_type="model",
                commit_message="Upload Q8_0 GGUF",
            )

    if not args.skip_08b:
        repo_08b = f"{ns}/couplet-qwen3.5-0.8b-gguf"
        upload_model_repo(
            api=api,
            repo_id=repo_08b,
            gguf_dir=REPO_ROOT / "artifacts" / "gguf" / "qwen35_08b_grpo",
            model_card=REPO_ROOT / "deploy" / "hf" / "MODEL_CARD_08B.md",
            private=private,
            include_q8=not args.skip_q8,
        )

    if args.wait:
        wait_for_space(api, space_id, direct_host, token, timeout_s=args.wait_timeout)


if __name__ == "__main__":
    main()
