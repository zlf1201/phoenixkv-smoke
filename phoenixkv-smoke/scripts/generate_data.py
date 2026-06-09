#!/usr/bin/env python3
"""生成 synthetic delayed-reference 数据。

默认（短上下文）-> data/processed/smoke_100.jsonl
  5 类 anchor (number / date / entity / code_symbol / preference)，每类 20 条，共 100 条，
  每条含 8 轮 distractor。

--long-context（长上下文）-> data/processed/smoke_100_long.jsonl
  同样 100 条 / 5 类 / 每类 20 条，但每条 24 轮 distractor、每轮 70–100 词，
  full_conversation 近似 2000–4000 token，使 sliding window(1024) 真的会裁掉早期 anchor。
  逐条自动验证，失败则重新生成该样本。

所有随机性由 --seed 固定。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许直接运行脚本时找到 src 包
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen  # noqa: E402
from phoenixkv_smoke.config_io import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 synthetic delayed-reference 数据")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-type", type=int, default=20)
    parser.add_argument(
        "--distractor-turns",
        type=int,
        default=None,
        help="每条样本的 distractor 轮数；默认短上下文 8、--long-context 24",
    )
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="生成 2000–4000 token 的长上下文数据集（含验证与字段扩展）",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rng = set_seed(args.seed)

    if args.long_context:
        n_distractor = args.distractor_turns or data_gen.LONG_DISTRACTOR_TURNS
        out = args.out or str(ROOT / "data" / "processed" / "smoke_100_long.jsonl")
        samples = data_gen.generate_long_samples(
            per_type=args.per_type, num_distractor_turns=n_distractor, rng=rng
        )
    else:
        n_distractor = args.distractor_turns or data_gen.NUM_DISTRACTOR_TURNS
        out = args.out or str(ROOT / "data" / "processed" / "smoke_100.jsonl")
        samples = data_gen.generate_samples(
            per_type=args.per_type, num_distractor_turns=n_distractor, rng=rng
        )

    data_gen.write_jsonl(samples, out)

    # 简要统计（不写死任何实验结论）
    counts: dict[str, int] = {}
    for s in samples:
        counts[s["anchor_type"]] = counts.get(s["anchor_type"], 0) + 1
    print(f"[generate_data] wrote {len(samples)} samples -> {out}")
    print(f"[generate_data] per anchor_type: {counts}")

    if args.long_context:
        toks = [s["full_tokens_approx"] for s in samples]
        n_sw1024 = sum(s["sliding_1024_contains_answer"] for s in samples)
        n_sw512 = sum(s["sliding_512_contains_answer"] for s in samples)
        print(
            f"[generate_data] full_tokens_approx: min={min(toks)} "
            f"max={max(toks)} avg={sum(toks) / len(toks):.0f}"
        )
        print(
            f"[generate_data] sliding_1024_contains_answer={n_sw1024}/{len(samples)} "
            f"(应为 0), sliding_512_contains_answer={n_sw512}/{len(samples)} (应为 0)"
        )
        print("[generate_data] 全部样本已通过逐条验证（生成时强制）。")


if __name__ == "__main__":
    main()
