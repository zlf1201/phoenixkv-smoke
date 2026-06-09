"""配置读取与随机种子固定。

支持嵌套结构（backend / methods / dataset_path），所有 seed 统一在此设置。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    seed: int = 42
    per_type: int = 20            # 每类 anchor 的样本数（数据生成用）
    num_distractor_turns: int = 8 # 每条样本的 distractor 轮数（数据生成用）
    window_tokens: int = 1024     # sliding_window / recent context 保留的尾部 token 数
    top_k: int = 3                # retrieval 取回的 chunk 数
    dataset_path: str | None = None
    methods: list[str] | None = None
    backend: dict[str, Any] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path) -> Config:
    """从 YAML 加载配置。缺失字段使用 Config 默认值。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(
        seed=data.get("seed", 42),
        per_type=data.get("per_type", 20),
        num_distractor_turns=data.get("num_distractor_turns", 8),
        window_tokens=data.get("window_tokens", 1024),
        top_k=data.get("top_k", 3),
        dataset_path=data.get("dataset_path"),
        methods=data.get("methods"),
        backend=data.get("backend") or {},
        paths=data.get("paths") or {},
        raw=data,
    )


def set_seed(seed: int) -> random.Random:
    """固定全局 seed，并返回一个独立的 Random 实例供需要的模块使用。"""
    random.seed(seed)
    return random.Random(seed)
