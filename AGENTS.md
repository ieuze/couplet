# couplet-qwen

Modern Chinese couplet generation model post-trained from `Qwen3.5-2B-Base` (and `Qwen3.5-0.8B-Base` control) on `wb14123/couplet`, packaged as text-only GGUF for cheap CPU inference (`HF Spaces Docker + Cloudflare Pages/Worker`).

## Key conventions

- License: **AGPL-3.0-only** (dataset `wb14123/couplet` is AGPL-3.0; keep attribution and repo link visible in web footer and model cards).
- Text-only backbone: always load `Qwen3_5ForCausalLM` (drops `model.visual` and `mtp`).
- Prompt format: `上联：{upper}\n下联：` → `{lower}<|endoftext|>`.
- Collator rule: `eos_token` and `pad_token` are both `<|endoftext|>` (id `248044`); NEVER mask labels by `token_id == pad_token_id` — mask strictly by prompt length and trailing pad positions so the target EOS contributes to cross-entropy loss.
- No cross-sample sequence packing without explicit Gated DeltaNet `cu_seqlens` reset; use `group_by_length=True` batching.
- Single source of truth for couplet rules: `src/couplet_qwen/rules.py` (used by data prep, GRPO rewards, evaluation, and FastAPI server).

## Verification

```bash
uv run pytest tests/ -v
uv run ruff check src/ tests/ server/
```
