"""long-context 数据生成测试。

为保持快速，用 per_type=2（共 10 条）；约束与 100 条一致。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import chunking, data_gen, methods, retrieval  # noqa: E402
from phoenixkv_smoke.config_io import set_seed  # noqa: E402

LONG_FIELDS = {
    "sample_id",
    "anchor_type",
    "anchor_text",
    "answer",
    "distractor_turns",
    "recall_question",
    "full_conversation",
    "gold_chunk_id",
    "anchor_turn_id",
    "answer_normalized",
    "full_tokens_approx",
    "sliding_1024_contains_answer",
    "sliding_512_contains_answer",
}


def _samples(per_type=2):
    rng = set_seed(42)
    return data_gen.generate_long_samples(
        per_type=per_type, num_distractor_turns=24, rng=rng
    )


def test_counts_and_distractor_turns():
    samples = _samples()
    assert len(samples) == len(data_gen.ANCHOR_TYPES) * 2
    for s in samples:
        assert len(s["distractor_turns"]) == 24


def test_all_long_fields_present():
    for s in _samples():
        assert LONG_FIELDS <= set(s), f"缺字段: {LONG_FIELDS - set(s)}"


def test_distractor_word_count_in_range():
    for s in _samples():
        for d in s["distractor_turns"]:
            n = len(d.split())
            assert 70 <= n <= 100


def test_token_count_in_2000_4000():
    for s in _samples():
        assert 2000 <= s["full_tokens_approx"] <= 4000


def test_answer_only_in_anchor_text():
    for s in _samples():
        ans = data_gen.normalize_answer(s["answer"])
        assert ans in data_gen.normalize_answer(s["anchor_text"])
        assert ans not in data_gen.normalize_answer(" ".join(s["distractor_turns"]))
        assert ans not in data_gen.normalize_answer(s["recall_question"])


def test_full_context_contains_answer():
    for s in _samples():
        assert s["answer"] in methods.full_context(s)


def test_sliding_1024_excludes_answer():
    for s in _samples():
        assert s["sliding_1024_contains_answer"] == 0
        assert s["answer"] not in methods.sliding_window(s, window_tokens=1024)


def test_retrieval_top3_hits_gold_chunk():
    for s in _samples():
        history = s["full_conversation"][:-1]  # 去掉 recall 轮
        chunks = chunking.turn_level_chunks(history)
        hits = [
            rc.text for rc in retrieval.retrieve_top_k(s["recall_question"], chunks, 3)
        ]
        assert chunks[s["gold_chunk_id"]] in hits
        assert s["answer"] in chunks[s["gold_chunk_id"]]


def test_deterministic_with_same_seed():
    assert _samples() == _samples()
