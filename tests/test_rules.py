from couplet_qwen.rules import (
    compute_grpo_reward,
    compute_grpo_reward_v2,
    evaluate_pair,
    get_tones,
    normalize_couplet,
    repeat_pattern,
)


def test_normalize_and_classical_pair():
    assert normalize_couplet("春 风 又 绿 江 南 岸") == "春风又绿江南岸"
    sc = evaluate_pair("春风又绿江南岸", "秋月重辉塞北天")
    assert sc.length_ok
    assert sc.punct_ok
    assert sc.no_same_pos_char
    assert sc.end_tone_ok
    assert sc.traditional_end_ok
    assert sc.strict_pass
    assert sc.meter_score >= 0.75


def test_entering_tone_override():
    # 白、竹、国、十、读、一 are tone 1/2 in Mandarin but entering tones (ze) in Pingshui Rhyme.
    tones = get_tones("白竹国十读一春风")
    assert tones[:6] == ["ze", "ze", "ze", "ze", "ze", "ze"]
    assert tones[6:] == ["ping", "ping"]


def test_repeat_mirror_palindrome():
    assert repeat_pattern("上海自来水来自海上") == (0, 1, 2, 3, 4, 3, 2, 1, 0)
    good = evaluate_pair("上海自来水来自海上", "黄山落叶松叶落山黄")
    assert good.has_upper_repeat
    assert good.repeat_mirror_ok
    assert good.strict_pass

    bad = evaluate_pair("上海自来水来自海上", "黄山落叶松林茂盛青")
    assert bad.has_upper_repeat
    assert not bad.repeat_mirror_ok
    assert not bad.strict_pass


def test_punctuation_position_alignment_allows_qa_pairs():
    # Classical Q&A couplet: '？' matched by '，' at the exact same index.
    sc = evaluate_pair("何处天仓？茫茫古洞遗白石", "有灵太乙，皎皎神龙卧青山")
    assert sc.length_ok
    assert sc.punct_ok
    assert sc.strict_pass


def test_same_pos_collision_and_length_failure():
    col = evaluate_pair("今天中午吃什么", "明天中午吃什么")
    assert col.same_pos_collisions > 0
    assert not col.no_same_pos_char
    assert not col.strict_pass

    short = evaluate_pair("人工智能改变世界", "人类智慧")
    assert not short.length_ok
    assert not short.strict_pass


def test_grpo_reward_ordering_and_bounds():
    r_good, bd_good = compute_grpo_reward("春风又绿江南岸", "秋月重辉塞北天")
    r_bad_len, _ = compute_grpo_reward("春风又绿江南岸", "秋月重辉")
    r_leak, _ = compute_grpo_reward("春风又绿江南岸", "下联：秋月重辉塞北天\n多一行")

    assert -2.0 <= r_bad_len <= 2.0
    assert -2.0 <= r_leak <= 2.0
    assert -2.0 <= r_good <= 2.0
    assert r_good > 1.3
    assert bd_good["r_format"] == 0.5
    assert r_good > r_bad_len
    assert r_good > r_leak


def test_grpo_reward_v2_stronger_tone_length_and_strict_bonus():
    # Ping-ending modern upper ('忧' = ping): lower ending in ze ('度' = ze) beats ping ('方')
    r_ok, bd_ok = compute_grpo_reward_v2("本地部署隐私无忧", "全球通联信息有度")
    r_bad_tone, bd_bad_tone = compute_grpo_reward_v2("本地部署隐私无忧", "全球通联信息有方")
    r_short, bd_short = compute_grpo_reward_v2("没有名字的怪物", "难为情关美人")

    assert -2.5 <= r_ok <= 2.5
    assert -2.5 <= r_bad_tone <= 2.5
    assert -2.5 <= r_short <= 2.5
    assert bd_ok["r_strict"] == 0.3
    assert bd_bad_tone["r_strict"] == 0.0
    # End-tone delta + strict bonus gives a large, unmistakable RL gradient
    assert (r_ok - r_bad_tone) >= 0.9
    assert bd_short["r_length"] == -0.4
    assert r_ok > r_bad_tone > r_short
