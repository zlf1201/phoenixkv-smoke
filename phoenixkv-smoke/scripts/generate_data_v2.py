#!/usr/bin/env python3
"""生成 Smoke-v2 数据：hard negatives + paraphrased recall。

默认 500 条（5 类 anchor × 100 条），每条含：
- 1 个 target anchor（最早位置）
- 3 个 hard negative anchors（同类型，不同答案，插在 distractor 中间）
- recall_question 从 5+ paraphrase 模板中随机选

-> data/processed/smoke_500_v2.jsonl

逐条自动验证（full_context 含 answer / sliding_1024 不含 / retrieval top-3 命中
target 而非 hard negative），失败则重新生成该样本。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen  # noqa: E402
from phoenixkv_smoke.config_io import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 Smoke-v2 数据")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=500, help="总样本数（会被整除为 5 的倍数）")
    parser.add_argument("--distractor-turns", type=int, default=data_gen.LONG_DISTRACTOR_TURNS)
    parser.add_argument("--hard-negatives", type=int, default=3)
    parser.add_argument("--output", default=str(ROOT / "data" / "processed" / "smoke_500_v2.jsonl"))
    args = parser.parse_args()

    per_type = args.num_samples // len(data_gen.ANCHOR_TYPES)
    if per_type * len(data_gen.ANCHOR_TYPES) != args.num_samples:
        print(f"[warn] num_samples={args.num_samples} 不能被 5 整除，调整为 {per_type * 5}")

    rng = set_seed(args.seed)
    samples = data_gen.generate_v2_samples(
        per_type=per_type,
        num_distractor_turns=args.distractor_turns,
        num_hard_negatives=args.hard_negatives,
        rng=rng,
    )
    data_gen.write_jsonl(samples, args.output)

    counts: dict[str, int] = {}
    for s in samples:
        counts[s["anchor_type"]] = counts.get(s["anchor_type"], 0) + 1
    toks = [s["full_tokens_approx"] for s in samples]
    n_sw1024 = sum(s["sliding_1024_contains_answer"] for s in samples)
    n_neg0 = sum(1 for s in samples if s["hard_negative_answers"])
    print(f"[generate_data_v2] wrote {len(samples)} samples -> {args.output}")
    print(f"[generate_data_v2] per anchor_type: {counts}")
    print(f"[generate_data_v2] full_tokens_approx: min={min(toks)} max={max(toks)} avg={sum(toks)/len(toks):.0f}")
    print(f"[generate_data_v2] sliding_1024_contains_answer={n_sw1024}/{len(samples)} (应为 0)")
    print(f"[generate_data_v2] samples with hard negatives={n_neg0}/{len(samples)} (应为 {len(samples)})")
    print("[generate_data_v2] 全部样本已通过逐条验证。")


if __name__ == "__main__":
    main()
