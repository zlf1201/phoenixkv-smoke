"""模型后端。

定义统一接口 BaseModelBackend.generate(prompt) -> str，并提供两个实现：

1. EchoOracleBackend —— 仅用于**打通 pipeline 的测试**，不用于正式结果。
   若 prompt 中包含某个 gold answer，则直接返回该 answer，否则返回 UNKNOWN。
2. HuggingFaceBackend —— 用 transformers 加载本地模型做真实生成。

约束（见 CLAUDE.md）：
- torch/transformers 未安装时给出清晰报错；
- 生成默认 temperature=0（贪心）；
- 单元测试不加载真实模型。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable


class BaseModelBackend(ABC):
    """所有后端的统一接口。"""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """对单个 prompt 生成文本。"""
        raise NotImplementedError


# =============================================================================
# 1. EchoOracleBackend（测试用，不产生正式结果）
# =============================================================================


class EchoOracleBackend(BaseModelBackend):
    """“作弊”后端：prompt 里出现哪个 gold answer 就回哪个。

    用途：在不加载真实模型的情况下验证整条 pipeline——full_context / rehydrate 的
    prompt 含 answer 时它能答出，sliding_window 把 answer 裁掉时它答 UNKNOWN。
    **不可用于正式实验结果。**
    """

    UNKNOWN = "UNKNOWN"

    def __init__(self, gold_answers: Iterable[str] = ()) -> None:
        # 候选答案集合；generate 时在 prompt 中查找它们是否出现。
        self.gold_answers = [g for g in gold_answers if g]

    def generate(self, prompt: str) -> str:
        present = [g for g in self.gold_answers if g in prompt]
        if not present:
            return self.UNKNOWN
        # 若多个候选都在，返回最长的那个（最具体），避免被较短子串干扰。
        return max(present, key=len)


# =============================================================================
# 2. HuggingFaceBackend（真实生成）
# =============================================================================


def _load_hf():
    """惰性导入 torch/transformers；缺失时给出清晰的安装指引。"""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:  # pragma: no cover - 取决于环境
        raise ImportError(
            "HuggingFaceBackend 需要 torch 与 transformers，但未能导入。\n"
            "请安装：pip install torch transformers\n"
            f"原始错误：{e}"
        ) from e
    return torch, AutoModelForCausalLM, AutoTokenizer


class HuggingFaceBackend(BaseModelBackend):
    """用 transformers 加载本地模型生成文本。"""

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        trust_remote_code: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.trust_remote_code = trust_remote_code

        torch, AutoModelForCausalLM, AutoTokenizer = _load_hf()
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        # cuda 上用 bf16 省显存/提速，cpu 上用 fp32。
        dtype = torch.bfloat16 if "cuda" in str(device) else torch.float32
        # transformers 5.x 用 dtype，旧版用 torch_dtype；两者都兼容。
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, trust_remote_code=trust_remote_code, dtype=dtype
            ).to(device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, trust_remote_code=trust_remote_code, torch_dtype=dtype
            ).to(device)
        self.model.eval()
        # 部分模型没有 pad_token，用 eos 兜底，避免生成时报警/报错。
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # 清空 model.generation_config 中的采样参数，避免与 greedy 冲突报警。
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

    def _encode(self, prompt: str):
        """instruct 模型走 chat template；否则按普通 completion 编码。"""
        torch = self._torch
        if getattr(self.tokenizer, "chat_template", None):
            input_ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(self.device)
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }
        return self.tokenizer(prompt, return_tensors="pt").to(self.device)

    def generate(self, prompt: str) -> str:
        torch = self._torch
        inputs = self._encode(prompt)

        gen_kwargs: dict = {"max_new_tokens": self.max_new_tokens}
        if self.temperature and self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            # temperature=0 -> 贪心解码（确定性）
            gen_kwargs.update(do_sample=False)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        # 只解码新生成的部分（去掉 prompt 本身）
        input_len = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0][input_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()


# =============================================================================
# 工厂
# =============================================================================


def get_backend(name: str, **kwargs) -> BaseModelBackend:
    name = name.lower()
    if name in ("echo", "oracle", "echo_oracle"):
        return EchoOracleBackend(**kwargs)
    if name in ("hf", "huggingface"):
        return HuggingFaceBackend(**kwargs)
    raise ValueError(f"未知后端: {name!r}（可选：'echo' / 'hf'）")
