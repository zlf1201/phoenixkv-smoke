"""data_gen 模块单元测试。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen  # noqa: E402
from phoenixkv_smoke.config_io import set_seed  # noqa: E402


def _samples():
    rng = set_seed(42)
    return data_gen.generate_samples(per_type=20, num_distractor_turns=8, rng=rng)


def test_total_count_is_100():
    assert len(_samples()) == 100


def test_20_per_anchor_type():
    counts: dict[str, int] = {}
    for s in _samples():
        counts[s["anchor_type"]] = counts.get(s["anchor_type"], 0) + 1
    assert counts == {t: 20 for t in data_gen.ANCHOR_TYPES}


def test_required_fields_present():
    required = {
        "sample_id",
        "anchor_type",
        "anchor_text",
        "answer",
        "distractor_turns",
        "recall_question",
        "full_conversation",
    }
    for s in _samples():
        assert required <= set(s), f"缺字段: {required - set(s)}"


def test_every_sample_has_answer_in_anchor_text():
    """每条样本都必须有 answer，且 answer 出现在 anchor_text 中。"""
    for s in _samples():
        assert s["answer"], f"{s['sample_id']} 缺 answer"
        assert s["answer"] in s["anchor_text"], (
            f"{s['sample_id']} 的 answer 未出现在 anchor_text 中"
        )


def test_distractor_turns_fixed_at_8():
    for s in _samples():
        assert len(s["distractor_turns"]) == 8


def test_sample_ids_unique():
    ids = [s["sample_id"] for s in _samples()]
    assert len(ids) == len(set(ids))


def test_deterministic_with_same_seed():
    rng1 = set_seed(42)
    a = data_gen.generate_samples(per_type=20, num_distractor_turns=8, rng=rng1)
    rng2 = set_seed(42)
    b = data_gen.generate_samples(per_type=20, num_distractor_turns=8, rng=rng2)
    assert a == b
