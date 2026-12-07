from couplet_qwen.train.collator import (
    LORA_TARGET_MODULES,
    build_sft_example,
    collate_sft_batch,
)


def test_eos_equals_pad_is_never_masked_on_target_end():
    """Regression guard for Qwen3.5 where eos_token_id == pad_token_id == 248044."""
    eos_id = 248044
    ex1 = build_sft_example(prompt_ids=[10, 11, 12], target_ids=[20, 21], eos_token_id=eos_id)
    ex2 = build_sft_example(prompt_ids=[10, 11], target_ids=[30, 31, 32, 33], eos_token_id=eos_id)

    assert ex1["input_ids"] == [10, 11, 12, 20, 21, eos_id]
    assert ex1["labels"] == [-100, -100, -100, 20, 21, eos_id]
    assert ex2["labels"] == [-100, -100, 30, 31, 32, 33, eos_id]

    batch = collate_sft_batch([ex1, ex2], pad_token_id=eos_id, pad_to_multiple_of=8)
    assert len(batch["input_ids"][0]) == 8
    assert len(batch["input_ids"][1]) == 8

    # ex1 real EOS at index 5 MUST remain 248044 in labels; padding at 6..7 MUST be -100.
    assert batch["input_ids"][0] == [10, 11, 12, 20, 21, eos_id, eos_id, eos_id]
    assert batch["labels"][0] == [-100, -100, -100, 20, 21, eos_id, -100, -100]
    assert batch["attention_mask"][0] == [1, 1, 1, 1, 1, 1, 0, 0]

    # ex2 real EOS at index 6 MUST remain 248044; padding at index 7 MUST be -100.
    assert batch["labels"][1] == [-100, -100, 30, 31, 32, 33, eos_id, -100]
    assert batch["attention_mask"][1] == [1, 1, 1, 1, 1, 1, 1, 0]


def test_truncation_keeps_eos():
    eos_id = 248044
    ex = build_sft_example(
        prompt_ids=list(range(10)),
        target_ids=list(range(100, 115)),
        eos_token_id=eos_id,
        max_length=12,
    )
    assert len(ex["input_ids"]) == 12
    assert ex["input_ids"][-1] == eos_id
    assert ex["labels"][-1] == eos_id


def test_qwen35_exact_lora_target_modules():
    # Verified directly from Qwen/Qwen3.5-2B-Base and 0.8B-Base safetensors index.
    expected = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert set(LORA_TARGET_MODULES) == expected
    assert "in_proj_qkvz" not in LORA_TARGET_MODULES
