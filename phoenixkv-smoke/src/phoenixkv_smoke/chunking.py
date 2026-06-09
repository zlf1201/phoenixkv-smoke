"""上下文切分。

冒烟版本提供两种粒度：
- turn_level_chunks : 把对话按**轮**切分，每轮渲染成 "role: content" 作为一个 chunk
                      （phoenix_rehydrate_sim 用它来建 Cold metadata / 做检索）
- chunk_text        : 把一段纯文本按非空行切分（保留的工具函数）
"""
from __future__ import annotations


def render_turn(turn: dict) -> str:
    """把一个对话轮渲染成单行 "role: content"。"""
    return f"{turn.get('role', 'user')}: {turn.get('content', '')}"


def turn_level_chunks(turns: list[dict]) -> list[str]:
    """把对话轮列表切分为 turn-level chunk（每轮一个 chunk）。"""
    return [render_turn(t) for t in turns]


def chunk_text(context: str) -> list[str]:
    """将一段文本按非空行切分为 chunk 列表。"""
    return [line.strip() for line in context.split("\n") if line.strip()]
