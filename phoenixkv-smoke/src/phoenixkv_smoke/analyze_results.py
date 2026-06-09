"""分析预测结果。

读取 run_experiment 产出的 smoke_predictions.csv，给出：
- 按方法聚合（overall）
- 按 方法 × anchor_type 细分

输出按 (method, anchor_type) 细分的 CSV，方便看不同 anchor 类型下的表现差异。
所有数字都来自预测 CSV，不虚构。
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

BY_TYPE_FIELDS = [
    "method",
    "anchor_type",
    "n",
    "exact_match_rate",
    "retrieval_hit_rate",
    "avg_extra_tokens",
]


def _read_rows(predictions_path: str | Path) -> list[dict]:
    with open(predictions_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    em = sum(int(r["exact_match"]) for r in rows) / n if n else 0.0
    hits = [int(r["retrieval_hit"]) for r in rows if r["retrieval_hit"] not in ("", None)]
    hit_rate = round(sum(hits) / len(hits), 4) if hits else ""
    extra = sum(int(r["extra_tokens"]) for r in rows) / n if n else 0.0
    return {
        "n": n,
        "exact_match_rate": round(em, 4),
        "retrieval_hit_rate": hit_rate,
        "avg_extra_tokens": round(extra, 1),
    }


def summarize_by_method(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["method"]].append(r)
    return [{"method": m, **_aggregate(rs)} for m, rs in groups.items()]


def summarize_by_type(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["anchor_type"])].append(r)
    out = []
    for (method, anchor_type), rs in groups.items():
        agg = _aggregate(rs)
        out.append({"method": method, "anchor_type": anchor_type, **agg})
    return out


def analyze(predictions_path: str | Path, out_path: str | Path) -> tuple[list[dict], list[dict]]:
    rows = _read_rows(predictions_path)
    by_method = summarize_by_method(rows)
    by_type = summarize_by_type(rows)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BY_TYPE_FIELDS)
        writer.writeheader()
        writer.writerows(by_type)

    return by_method, by_type
