#!/usr/bin/env python3
"""分析 smoke_predictions[_sweep].csv。

输出多维聚合：
- accuracy by method
- accuracy by anchor_type
- accuracy by window_tokens
- accuracy by top_k
- retrieval_hit_rate / retrieval_precision / wrong_retrieval_rate（仅 rehydrate）

-> outputs/metrics/smoke_analysis_detailed.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _read_rows(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _agg(rs: list[dict]) -> dict[str, Any]:
    n = len(rs)
    em = sum(int(r["exact_match"]) for r in rs) / n if n else 0.0

    def _avg(key):
        vals = [float(r[key]) for r in rs if r.get(key) not in ("", None)]
        return round(sum(vals) / len(vals), 4) if vals else ""

    def _rate(key):
        vals = [int(r[key]) for r in rs if r.get(key) not in ("", None)]
        return round(sum(vals) / len(vals), 4) if vals else ""

    extra_vals = [int(r["extra_tokens"]) for r in rs if r.get("extra_tokens") not in ("", None)]
    avg_extra = round(sum(extra_vals) / len(extra_vals), 1) if extra_vals else ""

    return {
        "n": n,
        "exact_match_rate": round(em, 4),
        "retrieval_hit_rate": _rate("retrieval_hit"),
        "retrieval_precision": _avg("retrieval_precision"),
        "wrong_retrieval_rate": _rate("wrong_retrieval_hit"),
        "target_retrieved_rate": _rate("target_retrieved"),
        "avg_target_rank": _avg("target_rank"),
        "avg_hard_neg_retrieved": _avg("num_hard_negatives_retrieved"),
        "prediction_contains_target_rate": _rate("prediction_contains_target"),
        "prediction_contains_hard_negative_rate": _rate("prediction_contains_hard_negative"),
        "confusion_rate": _rate("confused_by_hard_negative"),
        "avg_extra_tokens": avg_extra,
    }


def _group(rows, key):
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    return groups


def _multi_group(rows, keys):
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def analyze(predictions_path, out_path):
    rows = _read_rows(predictions_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. by method
    by_method = [{"method": m, **_agg(rs)} for m, rs in _group(rows, "method").items()]
    # 2. by anchor_type
    by_type = [{"anchor_type": t, **_agg(rs)} for t, rs in _group(rows, "anchor_type").items()]
    # 3. by method × anchor_type
    by_method_type = [
        {"method": m, "anchor_type": t, **_agg(rs)}
        for (m, t), rs in _multi_group(rows, ["method", "anchor_type"]).items()
    ]
    # 4. by method × window_tokens（如果有 sweep）
    has_sweep = rows[0].get("window_tokens", "") != ""
    by_method_wt = []
    by_method_tk = []
    if has_sweep:
        by_method_wt = [
            {"method": m, "window_tokens": wt, **_agg(rs)}
            for (m, wt), rs in _multi_group(rows, ["method", "window_tokens"]).items()
        ]
        by_method_tk = [
            {"method": m, "top_k": tk, **_agg(rs)}
            for (m, tk), rs in _multi_group(rows, ["method", "top_k"]).items()
        ]

    # 检查是否有新字段
    has_new_fields = "target_retrieved" in rows[0]

    # 写 CSV（多 section 分开，用空行分隔）
    _METRIC_KEYS = ["exact_match_rate", "retrieval_hit_rate", "retrieval_precision",
                    "wrong_retrieval_rate"]
    if has_new_fields:
        _METRIC_KEYS += ["target_retrieved_rate", "avg_target_rank", "avg_hard_neg_retrieved",
                         "prediction_contains_target_rate", "prediction_contains_hard_negative_rate",
                         "confusion_rate"]
    _METRIC_KEYS += ["avg_extra_tokens"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["=== accuracy by method ==="])
        w.writerow(["method", "n"] + _METRIC_KEYS)
        for r in sorted(by_method, key=lambda x: x["method"]):
            w.writerow([r["method"], r["n"]] + [r.get(k, "") for k in _METRIC_KEYS])
        w.writerow([])
        w.writerow(["=== accuracy by anchor_type ==="])
        w.writerow(["anchor_type", "n", "exact_match_rate"])
        for r in sorted(by_type, key=lambda x: x["anchor_type"]):
            w.writerow([r["anchor_type"], r["n"], r["exact_match_rate"]])
        w.writerow([])
        w.writerow(["=== accuracy by method × anchor_type ==="])
        w.writerow(["method", "anchor_type", "n", "exact_match_rate"])
        for r in sorted(by_method_type, key=lambda x: (x["method"], x["anchor_type"])):
            w.writerow([r["method"], r["anchor_type"], r["n"], r["exact_match_rate"]])
        if has_sweep:
            w.writerow([])
            w.writerow(["=== accuracy by method × window_tokens ==="])
            w.writerow(["method", "window_tokens", "n"] + _METRIC_KEYS)
            for r in sorted(by_method_wt, key=lambda x: (x["method"], int(x["window_tokens"]))):
                w.writerow([r["method"], r["window_tokens"], r["n"]] + [r.get(k, "") for k in _METRIC_KEYS])
            w.writerow([])
            w.writerow(["=== accuracy by method × top_k ==="])
            w.writerow(["method", "top_k", "n"] + _METRIC_KEYS)
            for r in sorted(by_method_tk, key=lambda x: (x["method"], int(x["top_k"]))):
                w.writerow([r["method"], r["top_k"], r["n"]] + [r.get(k, "") for k in _METRIC_KEYS])

    # 打印 by method 总览
    print(f"[analyze] read {predictions_path}")
    print(f"[analyze] wrote detailed analysis -> {out_path}")
    print("[analyze] by method:")
    for r in sorted(by_method, key=lambda x: x["method"]):
        print(
            f"  {r['method']:<24} n={r['n']:<4} "
            f"EM={r['exact_match_rate']:<6} "
            f"hit={str(r.get('retrieval_hit_rate','')):<6} "
            f"confused={str(r.get('confusion_rate','')):<6}"
        )

    if has_sweep:
        print("[analyze] by method × top_k:")
        for r in sorted(by_method_tk, key=lambda x: (x["method"], int(x["top_k"]))):
            print(
                f"  {r['method']:<24} tk={r['top_k']:<3} "
                f"EM={r['exact_match_rate']:<6} hit={str(r.get('retrieval_hit_rate','')):<6} "
                f"confused={str(r.get('confusion_rate','')):<6}"
            )

    return by_method, by_type, by_method_type, by_method_wt, by_method_tk


def main():
    parser = argparse.ArgumentParser(description="分析冒烟实验预测结果")
    parser.add_argument(
        "--predictions",
        default=str(ROOT / "outputs" / "predictions" / "smoke_predictions.csv"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "metrics" / "smoke_analysis_detailed.csv"),
    )
    args = parser.parse_args()
    analyze(args.predictions, args.out)


if __name__ == "__main__":
    main()
