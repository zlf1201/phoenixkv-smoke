"""run_experiment 端到端测试（用 EchoOracle，不加载真实模型）。"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen, methods, run_experiment  # noqa: E402
from phoenixkv_smoke.config_io import Config  # noqa: E402

PRED_FIELDS = [
    "sample_id",
    "anchor_type",
    "method",
    "prediction",
    "answer",
    "exact_match",
    "retrieval_hit",
    "retrieval_precision",
    "wrong_retrieval_hit",
    "target_retrieved",
    "target_rank",
    "num_hard_negatives_retrieved",
    "prediction_contains_target",
    "prediction_contains_hard_negative",
    "confused_by_hard_negative",
    "prompt_tokens_approx",
    "extra_tokens",
    "window_tokens",
    "top_k",
]


def _long_dataset(tmp_path) -> Path:
    rng = __import__("random").Random(42)
    samples = data_gen.generate_long_samples(per_type=1, num_distractor_turns=24, rng=rng)
    path = tmp_path / "long.jsonl"
    data_gen.write_jsonl(samples, path)
    return path


def _run(tmp_path):
    data_path = _long_dataset(tmp_path)
    cfg = Config(seed=42, window_tokens=1024, top_k=3)
    pred_path = tmp_path / "pred.csv"
    metric_path = tmp_path / "metric.csv"
    rows, summary = run_experiment.run(cfg, data_path, pred_path, metric_path)
    return rows, summary, pred_path, metric_path


def test_predictions_csv_has_exact_fields(tmp_path):
    _, _, pred_path, _ = _run(tmp_path)
    with open(pred_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == PRED_FIELDS
        rows = list(reader)
    # 5 类 anchor * 1 条 * 8 方法 = 40 行
    assert len(rows) == 40


def test_four_methods_per_sample(tmp_path):
    rows, _, _, _ = _run(tmp_path)
    methods_seen = {r["method"] for r in rows}
    assert "full_context" in methods_seen
    assert "phoenix_rehydrate_sim" in methods_seen
    assert "phoenix_rehydrate_type_adaptive" in methods_seen
    assert "phoenix_rehydrate_type_adaptive_no_candidate" in methods_seen
    assert "phoenix_rehydrate_type_adaptive_candidate_only" in methods_seen


def test_forgetting_and_recovery(tmp_path):
    """长上下文 + EchoOracle：sliding 答不出，rehydrate 答得出。"""
    rows, summary, _, _ = _run(tmp_path)
    by_method = {s["method"]: s for s in summary}
    assert by_method["full_context"]["exact_match_rate"] == 1.0
    assert by_method["sliding_window"]["exact_match_rate"] == 0.0
    assert by_method["phoenix_no_rehydrate"]["exact_match_rate"] == 0.0
    assert by_method["phoenix_rehydrate_sim"]["exact_match_rate"] == 1.0


def test_retrieval_hit_only_for_rehydrate(tmp_path):
    rows, summary, _, _ = _run(tmp_path)
    rehydrate_methods = {m for m in methods.METHODS if "rehydrate" in m and m != "phoenix_no_rehydrate"}
    for r in rows:
        if r["method"] in rehydrate_methods:
            assert r["retrieval_hit"] in (0, 1)
            assert r["retrieval_precision"] not in ("", None)
        else:
            assert r["retrieval_hit"] == ""
            assert r["retrieval_precision"] == ""
    by_method = {s["method"]: s for s in summary}
    assert by_method["phoenix_rehydrate_sim"]["retrieval_hit_rate"] == 1.0
    assert by_method["sliding_window"]["retrieval_hit_rate"] == ""


def test_extra_tokens_sliding_is_zero(tmp_path):
    rows, _, _, _ = _run(tmp_path)
    for r in rows:
        if r["method"] in ("sliding_window", "phoenix_no_rehydrate"):
            assert int(r["extra_tokens"]) == 0
        if r["method"] == "phoenix_rehydrate_sim":
            assert int(r["extra_tokens"]) > 0
