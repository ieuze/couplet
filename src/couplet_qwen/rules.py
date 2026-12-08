"""Single source of truth for Chinese couplet rules, meter checks, and GRPO rewards."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Literal

from pypinyin import Style, pinyin

Tone = Literal["ping", "ze", "unknown"]

# Punctuation normalized to full-width Chinese forms and preserved for structural alignment.
PUNCT_MAP = str.maketrans(
    {
        ",": "，",
        ".": "。",
        ";": "；",
        ":": "：",
        "!": "！",
        "?": "？",
        "(": "（",
        ")": "）",
    }
)
PUNCT_CHARS = set("，。；：！？、—…《》「」『』（）·")

# High-frequency classical entering-tone (入声, Pingshui Rhyme) characters whose modern Mandarin
# reading merged into tone 1 or 2. Treating these as `ze` (仄) fixes the largest source of
# Mandarin-based tonal misjudgment in classical couplets.
# Carefully vetted to exclude non-entering characters.
ENTER_TONE_CHARS = frozenset(
    # Merged into Mandarin tone 1 (阴平) — Pingshui Rhyme entering-tone characters
    "一七八出失黑发屋哭突忽湿吃击激织积绩惜昔息熄夕悉析吸锡膝歇蝎揭接节结切跌贴铁帖"
    "缺约说削剥托脱缩桌捉卓琢拙茁酌灼戳摸泼拨割鸽搁喝磕括刮刷杀刹瞎鸭压押插掐夹塌擦撒"
    "拍拆摘劈剔踢漆戚督秃窟屈曲逼滴匹憋叔淑扑"
    # Merged into Mandarin tone 2 (阳平) — Pingshui Rhyme entering-tone characters
    "十什拾石实食蚀识直值植殖职执侄质白百伯柏帛泊博搏薄勃脖铂学觉绝决诀掘崛厥国郭革隔格阁葛"
    "合盒核劾阂涸活豁竹筑逐烛浊啄琢镯濯足族卒俗局橘菊鞠吉急极级及疾集籍即脊辑"
    "福幅辐蝠服伏佛弗拂毒独读渎牍犊骨滑猾划达答搭杂砸泽择责宅贼则"
    "别叠碟蝶谍迭杰洁劫竭捷截睫协挟胁额得德敌迪笛狄嫡涤习席袭媳"
    "察拔跋罚乏伐阀筏狭峡匣侠辖折哲蛰辙辄谪舌"
    "爵嚼角脚熟赎孰仆璞朴勺芍夺踱铎壳咳"
)

_WHITESPACE_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2A6DF
    )


def is_punct(ch: str) -> bool:
    if ch in PUNCT_CHARS:
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("P")


def normalize_couplet(text: str) -> str:
    """Remove whitespace (including char-spaced wb14123 format) and normalize punctuation."""
    text = text.strip().translate(PUNCT_MAP)
    text = _WHITESPACE_RE.sub("", text)
    return text


def get_tones(text: str) -> list[Tone]:
    """Return tone classification (`ping`, `ze`, `unknown`) for each character in `text`."""
    if not text:
        return []
    py_list = pinyin(text, style=Style.TONE3, neutral_tone_with_five=True, errors="default")
    tones: list[Tone] = []
    # pypinyin may group consecutive non-Chinese characters into one element; align char by char
    # when lengths differ so indexing never drifts.
    if len(py_list) != len(text):
        py_list = [
            pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True, errors="default")[0]
            for ch in text
        ]

    for ch, item in zip(text, py_list):
        if not is_cjk(ch):
            tones.append("unknown")
            continue
        syl = item[0] if item else ""
        digit = syl[-1] if syl and syl[-1].isdigit() else ""
        if ch in ENTER_TONE_CHARS and digit in ("1", "2"):
            tones.append("ze")
        elif digit in ("1", "2"):
            tones.append("ping")
        elif digit in ("3", "4"):
            tones.append("ze")
        else:
            tones.append("unknown")
    return tones


def repeat_pattern(text: str) -> tuple[int, ...]:
    """Return canonical repeat topology over non-punctuation characters."""
    seen: dict[str, int] = {}
    out: list[int] = []
    next_id = 0
    for ch in text:
        if is_punct(ch):
            continue
        if ch not in seen:
            seen[ch] = next_id
            next_id += 1
        out.append(seen[ch])
    return tuple(out)


def has_repeat(text: str) -> bool:
    pat = repeat_pattern(text)
    return len(set(pat)) < len(pat)


def has_excessive_char_run(text: str, max_run: int = 3) -> bool:
    """Detect degenerate repetition like '哈哈哈哈哈' not mirrored by upper."""
    run = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1] and not is_punct(text[i]):
            run += 1
            if run >= max_run:
                return True
        else:
            run = 1
    return False


def _clause_key_positions(length: int) -> list[int]:
    """Key tonal positions (0-indexed) for a clause of given character length."""
    if length <= 0:
        return []
    if length == 1:
        return [0]
    if length <= 4:
        return sorted({1, length - 1})
    if length == 5:
        return [1, 3, 4]
    if length == 7:
        return [1, 3, 5, 6]
    # Longer clauses: check all even 1-based positions (1, 3, 5, ...) plus the clause end.
    pos = list(range(1, length, 2))
    if (length - 1) not in pos:
        pos.append(length - 1)
    return pos


def _split_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    buf: list[str] = []
    for ch in text:
        if is_punct(ch):
            if buf:
                clauses.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        clauses.append("".join(buf))
    return clauses


@dataclass(frozen=True)
class RuleScore:
    upper: str
    lower: str
    length_ok: bool
    punct_ok: bool
    has_upper_repeat: bool
    repeat_mirror_ok: bool
    same_pos_collisions: int
    no_same_pos_char: bool
    end_tone_ok: bool
    traditional_end_ok: bool
    meter_score: float
    cjk_clean_ok: bool
    strict_pass: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_pair(upper: str, lower: str) -> RuleScore:
    """Evaluate all hard structural and tonal rules for a (upper, lower) couplet pair."""
    u = normalize_couplet(upper)
    d = normalize_couplet(lower)

    length_ok = bool(u) and bool(d) and len(u) == len(d)

    # Check punctuation positions match (allows classical Q&A pairs like '？' matched with '，').
    u_punct_pos = [i for i, ch in enumerate(u) if is_punct(ch)]
    d_punct_pos = [i for i, ch in enumerate(d) if is_punct(ch)]
    punct_ok = length_ok and (u_punct_pos == d_punct_pos)

    u_has_rep = has_repeat(u)
    if length_ok:
        u_pat = repeat_pattern(u)
        d_pat = repeat_pattern(d)
        if u_has_rep:
            repeat_mirror_ok = u_pat == d_pat
        else:
            # No repeat in upper: lower should not introduce degenerate 3+ consecutive repeats.
            repeat_mirror_ok = not has_excessive_char_run(d, max_run=3)
    else:
        repeat_mirror_ok = False

    if length_ok:
        collisions = sum(1 for a, b in zip(u, d) if not is_punct(a) and a == b)
    else:
        collisions = -1
    no_same_pos_char = length_ok and collisions == 0

    # Character cleanliness: no control chars, mostly CJK/alnum/punct, no replacement char.
    if d and not _CTRL_RE.search(d) and "\ufffd" not in d:
        non_punct_d = [ch for ch in d if not is_punct(ch)]
        cjk_ratio = sum(is_cjk(ch) for ch in non_punct_d) / max(len(non_punct_d), 1)
        # Allow alphanumeric only if upper also contains alphanumeric (e.g. "GPT", "5080").
        u_has_ascii = any(ch.isascii() and ch.isalnum() for ch in u)
        d_has_ascii = any(ch.isascii() and ch.isalnum() for ch in d)
        ascii_ok = (not d_has_ascii) or u_has_ascii
        cjk_clean_ok = bool(non_punct_d) and cjk_ratio >= 0.7 and ascii_ok
    else:
        cjk_clean_ok = False

    # Tonal checks (end tone + clause rhythm positions).
    end_tone_ok = False
    traditional_end_ok = False
    meter_score = 0.0
    if length_ok and punct_ok:
        u_clauses = _split_clauses(u)
        d_clauses = _split_clauses(d)
        if len(u_clauses) == len(d_clauses) and all(
            len(uc) == len(dc) for uc, dc in zip(u_clauses, d_clauses)
        ):
            u_end_tones = get_tones(u_clauses[-1]) if u_clauses else []
            d_end_tones = get_tones(d_clauses[-1]) if d_clauses else []
            ut = u_end_tones[-1] if u_end_tones else "unknown"
            dt = d_end_tones[-1] if d_end_tones else "unknown"
            traditional_end_ok = ut == "ze" and dt == "ping"
            if ut != "unknown" and dt != "unknown":
                end_tone_ok = ut != dt
            else:
                # Unknown tone (e.g. ASCII ending): do not fail hard.
                end_tone_ok = True

            checked = 0
            opposed = 0
            for uc, dc in zip(u_clauses, d_clauses):
                ut_list = get_tones(uc)
                dt_list = get_tones(dc)
                for idx in _clause_key_positions(len(uc)):
                    t1, t2 = ut_list[idx], dt_list[idx]
                    if t1 != "unknown" and t2 != "unknown":
                        checked += 1
                        if t1 != t2:
                            opposed += 1
            meter_score = opposed / checked if checked > 0 else 1.0

    strict_pass = (
        length_ok
        and punct_ok
        and repeat_mirror_ok
        and no_same_pos_char
        and end_tone_ok
        and cjk_clean_ok
    )

    return RuleScore(
        upper=u,
        lower=d,
        length_ok=length_ok,
        punct_ok=punct_ok,
        has_upper_repeat=u_has_rep,
        repeat_mirror_ok=repeat_mirror_ok,
        same_pos_collisions=collisions,
        no_same_pos_char=no_same_pos_char,
        end_tone_ok=end_tone_ok,
        traditional_end_ok=traditional_end_ok,
        meter_score=round(meter_score, 4),
        cjk_clean_ok=cjk_clean_ok,
        strict_pass=strict_pass,
    )


def compute_grpo_reward(upper: str, raw_completion: str) -> tuple[float, dict[str, float]]:
    """Compute verifiable composite reward in [-2.0, +2.0] for GRPO training.

    Components:
      - r_format: clean single-line output without leaked prefixes/newlines (+0.5 / -1.0)
      - r_length: exact length match (+0.6) with smooth distance penalty
      - r_punct: punctuation alignment (+0.2 / -0.2)
      - r_repeat: exact repeat topology mirror when upper repeats (+0.3) or clean non-repeat (+0.1)
      - r_no_copy: zero same-position collisions (+0.2, penalize each collision)
      - r_meter: end-tone opposition + key-position meter opposition (+0.2)
    """
    u = normalize_couplet(upper)
    stripped = raw_completion.strip()

    # Format check before stripping extra lines/prefixes.
    has_extra_lines = "\n" in stripped
    has_prefix_leak = any(stripped.startswith(p) for p in ("下联：", "下联:", "上联：", "上联:"))
    d = normalize_couplet(stripped.split("\n", 1)[0])
    score = evaluate_pair(u, d)

    if not d or not score.cjk_clean_ok or has_extra_lines or has_prefix_leak:
        r_format = -1.0
    else:
        r_format = 0.5

    len_diff = abs(len(u) - len(d))
    if len_diff == 0 and len(d) > 0:
        r_length = 0.6
    else:
        r_length = max(-1.0, -0.25 * len_diff)

    if score.length_ok:
        r_punct = 0.2 if score.punct_ok else -0.2
    else:
        r_punct = 0.0

    if score.has_upper_repeat:
        r_repeat = 0.3 if score.repeat_mirror_ok else -0.2
    else:
        r_repeat = 0.1 if score.repeat_mirror_ok else -0.2

    if score.length_ok:
        if score.same_pos_collisions == 0:
            r_no_copy = 0.2
        else:
            r_no_copy = max(-0.6, -0.2 * score.same_pos_collisions)
    else:
        r_no_copy = 0.0

    if score.length_ok and score.punct_ok:
        end_part = 0.1 if score.end_tone_ok else -0.1
        meter_part = 0.1 * (2.0 * score.meter_score - 1.0)
        r_meter = round(end_part + meter_part, 4)
    else:
        r_meter = 0.0

    total = max(-2.0, min(2.0, r_format + r_length + r_punct + r_repeat + r_no_copy + r_meter))
    breakdown = {
        "r_format": round(r_format, 4),
        "r_length": round(r_length, 4),
        "r_punct": round(r_punct, 4),
        "r_repeat": round(r_repeat, 4),
        "r_no_copy": round(r_no_copy, 4),
        "r_meter": round(r_meter, 4),
        "total": round(total, 4),
    }
    return round(total, 4), breakdown


def compute_grpo_reward_v2(upper: str, raw_completion: str) -> tuple[float, dict[str, float]]:
    """v2 composite verifiable reward in [-2.5, +2.5] targeting v1's modern failure modes.

    Key upgrades over v1:
      - Stronger end-tone opposition (+0.35 / -0.35 vs ±0.10) to fix ping->ze modern uppers.
      - Harsher length distance penalty (-0.40/char) to punish BPE 6-char collapse on 'XX的'/'的XX'.
      - Stronger repeat topology mirroring (+0.45 / -0.35) and anti-copying (-0.25/collision).
      - Explicit +0.30 strict-pass bonus when every hard constraint holds simultaneously.
    """
    u = normalize_couplet(upper)
    stripped = raw_completion.strip()

    has_extra_lines = "\n" in stripped
    has_prefix_leak = any(stripped.startswith(p) for p in ("下联：", "下联:", "上联：", "上联:"))
    d = normalize_couplet(stripped.split("\n", 1)[0])
    score = evaluate_pair(u, d)

    if not d or not score.cjk_clean_ok or has_extra_lines or has_prefix_leak:
        r_format = -1.0
    else:
        r_format = 0.4

    len_diff = abs(len(u) - len(d))
    if len_diff == 0 and len(d) > 0:
        r_length = 0.6
    else:
        r_length = max(-1.2, -0.4 * len_diff)

    if score.length_ok:
        r_punct = 0.2 if score.punct_ok else -0.25
    else:
        r_punct = 0.0

    if score.has_upper_repeat:
        r_repeat = 0.45 if score.repeat_mirror_ok else -0.35
    else:
        r_repeat = 0.1 if score.repeat_mirror_ok else -0.25

    if score.length_ok:
        if score.same_pos_collisions == 0:
            r_no_copy = 0.25
        else:
            r_no_copy = max(-0.8, -0.25 * score.same_pos_collisions)
    else:
        r_no_copy = 0.0

    if score.length_ok and score.punct_ok:
        end_part = 0.35 if score.end_tone_ok else -0.35
        meter_part = 0.15 * (2.0 * score.meter_score - 1.0)
        r_meter = round(end_part + meter_part, 4)
    else:
        r_meter = 0.0

    r_strict = 0.3 if (score.strict_pass and r_format > 0) else 0.0

    total = max(
        -2.5,
        min(2.5, r_format + r_length + r_punct + r_repeat + r_no_copy + r_meter + r_strict),
    )
    breakdown = {
        "r_format": round(r_format, 4),
        "r_length": round(r_length, 4),
        "r_punct": round(r_punct, 4),
        "r_repeat": round(r_repeat, 4),
        "r_no_copy": round(r_no_copy, 4),
        "r_meter": round(r_meter, 4),
        "r_strict": round(r_strict, 4),
        "total": round(total, 4),
    }
    return round(total, 4), breakdown
