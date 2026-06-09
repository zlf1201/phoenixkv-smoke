"""Tokenizer 抽象。

冒烟第一版**不**用真实 tokenizer，而用 whitespace 近似（默认）或字符近似。
但所有方法都只依赖下面的 `Tokenizer` 接口，因此以后可以无缝替换成真实
tokenizer（例如包一层 tiktoken / HF tokenizer，实现同样的两个方法即可）。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    def tokenize(self, text: str) -> list[str]: ...
    def detokenize(self, tokens: list[str]) -> str: ...


class WhitespaceTokenizer:
    """按空白切分的近似 tokenizer（默认）。"""

    def tokenize(self, text: str) -> list[str]:
        return text.split()

    def detokenize(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class CharTokenizer:
    """按字符切分的近似 tokenizer（可选）。"""

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def detokenize(self, tokens: list[str]) -> str:
        return "".join(tokens)


def default_tokenizer() -> Tokenizer:
    return WhitespaceTokenizer()


def count_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    tokenizer = tokenizer or default_tokenizer()
    return len(tokenizer.tokenize(text))


def keep_last_tokens(
    text: str, n: int | None, tokenizer: Tokenizer | None = None
) -> str:
    """只保留 text 末尾 n 个 token。n 为 None 或文本更短时原样返回。"""
    tokenizer = tokenizer or default_tokenizer()
    tokens = tokenizer.tokenize(text)
    if n is None or len(tokens) <= n:
        return text
    return tokenizer.detokenize(tokens[-n:])
