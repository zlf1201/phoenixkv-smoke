#!/usr/bin/env python3
"""跑冒烟实验：构造四方法 prompt -> backend 生成 -> 写预测与聚合指标 CSV。

后端 / 数据集 / 方法默认从 configs/smoke.yaml 读取，可用命令行覆盖。

支持 sweep 模式：同时跑多组 window_tokens × top_k 组合，输出带参数列的合并 CSV。

输出（单次模式）：
  outputs/predictions/smoke_predictions.csv
  outputs/metrics/smoke_metrics.csv

输出（sweep 模式）：
  outputs/predictions/smoke_predictions_sweep.csv
  outputs/metrics/smoke_metrics_sweep.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import run_experiment  # noqa: E402
from phoenixkv_smoke.config_io import load_config  # noqa: E402
from phoenixkv_smoke.model_backend import get_backend  # noqa: E402


def _pick(cli_value, cfg_value, default=None):
    """CLI 优先，其次 config，最后默认。"""
    if cli_value is not None:
        return cli_value
    if cfg_value is not None:
        return cfg_value
    return default


def _make_backend(args, cfg):
    bcfg = dict(cfg.backend)
    name = (args.backend or bcfg.get("name") or "echo").lower()
    if name in ("echo", "oracle"):
        print("[run_smoke] backend=echo/oracle（EchoOracleBackend，非正式模型结果）")
        return None  # run_experiment 用数据集 answer 构造默认 EchoOracle
    if name in ("hf", "huggingface"):
        model_name = _pick(args.model_name, bcfg.get("model_name"))
        if not model_name:
            raise SystemExit("huggingface 后端需要 model_name（config 或 --model-name）")
        device = _pick(args.device, bcfg.get("device"), "cpu")
        max_new_tokens = _pick(args.max_new_tokens, bcfg.get("max_new_tokens"), 64)
        temperature = _pick(args.temperature, bcfg.get("temperature"), 0.0)
        trust_remote_code = bool(args.trust_remote_code or bcfg.get("trust_remote_code"))
        print(
            f"[run_smoke] backend=huggingface model={model_name} device={device} "
            f"max_new_tokens={max_new_tokens} temperature={temperature}"
        )
        return get_backend(
            "hf",
            model_name=model_name,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            trust_remote_code=trust_remote_code,
        )
    raise SystemExit(f"未知 backend: {name!r}")


def _write_csv(rows: list[dict], fields: list[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="跑 PhoenixKV 冒烟实验")
    parser.add_argument("--config", default=str(ROOT / "configs" / "smoke.yaml"))
    parser.add_argument("--data", default=None, help="覆盖 config.dataset_path")
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条样本（调试用）")
    # 后端覆盖
    parser.add_argument("--backend", choices=["echo", "oracle", "hf", "huggingface"], default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    # sweep 参数
    parser.add_argument("--sweep", action="store_true", help="启动 sweep 模式（多组 window_tokens × top_k）")
    parser.add_argument("--sweep-window-tokens", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--sweep-top-k", type=int, nargs="+", default=[1, 3, 5])
    args = parser.parse_args()

    cfg = load_config(args.config)

    data_path = args.data or cfg.dataset_path or str(
        ROOT / "data" / "processed" / "smoke_100.jsonl"
    )
    if not Path(data_path).is_absolute():
        data_path = str(ROOT / data_path)

    backend = _make_backend(args, cfg)

    if not args.sweep:
        # 单次模式
        pred_path = args.predictions or str(ROOT / "outputs" / "predictions" / "smoke_predictions.csv")
        met_path = args.metrics or str(ROOT / "outputs" / "metrics" / "smoke_metrics.csv")
        rows, summary = run_experiment.run(
            cfg, data_path, pred_path, met_path,
            backend=backend, method_names=cfg.methods, limit=args.limit,
        )
        print(f"[run_smoke] data={data_path}")
        print(f"[run_smoke] wrote {len(rows)} predictions -> {pred_path}")
        print(f"[run_smoke] wrote metrics -> {met_path}")
        for r in summary:
            print(
                f"  {r['method']:<24} n={r['n']:<4} "
                f"exact_match_rate={r['exact_match_rate']:<6} "
                f"retrieval_hit_rate={str(r['retrieval_hit_rate']):<6} "
                f"avg_extra_tokens={r['avg_extra_tokens']}"
            )
        return

    # sweep 模式
    pred_path = args.predictions or str(ROOT / "outputs" / "predictions" / "smoke_predictions_sweep.csv")
    met_path = args.metrics or str(ROOT / "outputs" / "metrics" / "smoke_metrics_sweep.csv")

    all_rows: list[dict] = []
    all_summary: list[dict] = []
    combos = list(itertools.product(args.sweep_window_tokens, args.sweep_top_k))
    print(f"[run_smoke] sweep: {len(combos)} combos: window_tokens={args.sweep_window_tokens} × top_k={args.sweep_top_k}")

    for wt, tk in combos:
        print(f"\n[run_smoke] === window_tokens={wt}, top_k={tk} ===")
        # 临时文件（每轮覆盖）
        tmp_pred = ROOT / "outputs" / "predictions" / "_sweep_tmp.csv"
        tmp_met = ROOT / "outputs" / "metrics" / "_sweep_tmp.csv"
        rows, summary = run_experiment.run(
            cfg, data_path, tmp_pred, tmp_met,
            backend=backend, method_names=cfg.methods, limit=args.limit,
            window_tokens_override=wt, top_k_override=tk,
        )
        all_rows.extend(rows)
        all_summary.extend(summary)
        for r in summary:
            print(
                f"  {r['method']:<24} n={r['n']:<4} "
                f"EM={r['exact_match_rate']:<6} "
                f"hit={str(r['retrieval_hit_rate']):<6} "
                f"prec={str(r['retrieval_precision']):<6} "
                f"wrong={str(r['wrong_retrieval_rate']):<6} "
                f"extra_tok={r['avg_extra_tokens']}"
            )

    _write_csv(all_rows, run_experiment.PRED_FIELDS, pred_path)
    _write_csv(all_summary, run_experiment.METRIC_FIELDS, met_path)
    print(f"\n[run_smoke] sweep done: {len(all_rows)} predictions -> {pred_path}")
    print(f"[run_smoke] sweep done: {len(all_summary)} metric rows -> {met_path}")


if __name__ == "__main__":
    main()
