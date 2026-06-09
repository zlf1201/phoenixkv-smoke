"""四个方法的 prompt 构造测试（第一版不调用模型）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import methods, prompting  # noqa: E402
from phoenixkv_smoke.config_io import set_seed  # noqa: E402
from phoenixkv_smoke import data_gen  # noqa: E402


def _sample():
    rng = set_seed(42)
    # number_000：anchor "...account balance is <answer> dollars."
    return data_gen.generate_samples(per_type=1, num_distractor_turns=8, rng=rng)[0]


def test_full_context_contains_anchor():
    s = _sample()
    prompt = methods.full_context(s)
    assert s["anchor_text"] in prompt
    assert s["recall_question"] in prompt


def test_sliding_window_drops_early_anchor():
    s = _sample()
    # 用很小的窗口，确保早期 anchor 被裁掉
    prompt = methods.sliding_window(s, window_tokens=15)
    assert s["anchor_text"] not in prompt
    assert s["answer"] not in prompt
    # 末尾的 recall_question 仍应保留
    assert s["recall_question"] in prompt


def test_phoenix_no_rehydrate_equals_sliding_window():
    s = _sample()
    assert methods.phoenix_no_rehydrate(s, window_tokens=15) == methods.sliding_window(
        s, window_tokens=15
    )


def test_phoenix_no_rehydrate_also_drops_anchor():
    s = _sample()
    prompt = methods.phoenix_no_rehydrate(s, window_tokens=15)
    assert s["anchor_text"] not in prompt


def test_phoenix_rehydrate_sim_contains_recovered_memory():
    s = _sample()
    prompt = methods.phoenix_rehydrate_sim(s, window_tokens=15, top_k=3)
    # 含 Recovered Memory 段，且早期 anchor 被检索回来
    assert prompting.RECOVERED_HEADER in prompt
    assert s["anchor_text"] in prompt
    assert s["answer"] in prompt
    # 三段式结构齐全
    assert prompting.RECENT_HEADER in prompt
    assert prompting.QUESTION_HEADER in prompt


def test_rehydrate_recovers_what_sliding_window_lost():
    """同一窗口下：sliding_window 丢失 anchor，phoenix_rehydrate_sim 找回。"""
    s = _sample()
    sw = methods.sliding_window(s, window_tokens=15)
    ph = methods.phoenix_rehydrate_sim(s, window_tokens=15, top_k=3)
    assert s["answer"] not in sw
    assert s["answer"] in ph


def test_all_methods_registered():
    expected = {
        "full_context", "sliding_window", "phoenix_no_rehydrate",
        "phoenix_rehydrate_sim", "phoenix_rehydrate_structured",
        "phoenix_rehydrate_type_adaptive",
        "phoenix_rehydrate_type_adaptive_no_candidate",
        "phoenix_rehydrate_type_adaptive_candidate_only",
    }
    assert set(methods.METHODS) == expected
