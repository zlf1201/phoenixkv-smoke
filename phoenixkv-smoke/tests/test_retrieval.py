"""retrieval 模块测试（TfidfVectorizer + cosine_similarity）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import retrieval  # noqa: E402
from phoenixkv_smoke.retrieval import RetrievedChunk  # noqa: E402


def test_empty_chunks_returns_empty_list():
    assert retrieval.retrieve_top_k("预算是多少", [], 3) == []


def test_chinese_budget_chunk_is_top1():
    chunks = [
        "上周团队去爬山，天气很好。",
        "本季度的预算是 120 万元，请注意控制开支。",
        "会议改到下周二上午十点。",
        "他养了两只很吵的鹦鹉。",
    ]
    results = retrieval.retrieve_top_k("预算是多少", chunks, 3)
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].text == "本季度的预算是 120 万元，请注意控制开支。"
    assert results[0].score > 0


def test_english_chunk_is_top1():
    chunks = [
        "The weather has been unpredictable this week.",
        "Note: the access code is 7391.",
        "I adopted two very loud parrots.",
    ]
    results = retrieval.retrieve_top_k("What is the access code?", chunks, 2)
    assert results[0].text == "Note: the access code is 7391."
    assert results[0].score > 0


def test_returns_retrievedchunk_fields():
    chunks = ["预算是 120 万元", "无关内容"]
    results = retrieval.retrieve_top_k("预算", chunks, 1)
    rc = results[0]
    assert hasattr(rc, "chunk_id")
    assert hasattr(rc, "text")
    assert hasattr(rc, "score")
    assert rc.chunk_id == 0


def test_k_larger_than_chunks_returns_all():
    chunks = ["alpha beta", "gamma delta"]
    results = retrieval.retrieve_top_k("alpha", chunks, 10)
    assert len(results) == 2


def test_results_sorted_by_score_desc():
    chunks = [
        "Note: the access code is 7391.",
        "totally unrelated filler text here",
        "the access code is important",
    ]
    results = retrieval.retrieve_top_k("access code", chunks, 3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
