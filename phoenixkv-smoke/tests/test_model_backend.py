"""model_backend 测试（不加载真实模型）。"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import model_backend  # noqa: E402
from phoenixkv_smoke.model_backend import (  # noqa: E402
    BaseModelBackend,
    EchoOracleBackend,
    HuggingFaceBackend,
)

_HAS_HF = bool(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")
)


# --- EchoOracleBackend -------------------------------------------------------

def test_echo_returns_gold_when_present():
    backend = EchoOracleBackend(gold_answers=["7391"])
    assert backend.generate("Context: the access code is 7391.\nAnswer:") == "7391"


def test_echo_returns_unknown_when_absent():
    backend = EchoOracleBackend(gold_answers=["7391"])
    assert backend.generate("no relevant information here") == EchoOracleBackend.UNKNOWN


def test_echo_picks_longest_match():
    backend = EchoOracleBackend(gold_answers=["Room", "Room-100"])
    assert backend.generate("the meeting is in Room-100 today") == "Room-100"


def test_echo_is_base_backend():
    assert isinstance(EchoOracleBackend(), BaseModelBackend)


def test_get_backend_echo():
    assert isinstance(model_backend.get_backend("echo"), EchoOracleBackend)


def test_get_backend_unknown_raises():
    with pytest.raises(ValueError):
        model_backend.get_backend("does-not-exist")


# --- HuggingFaceBackend ------------------------------------------------------

def test_hf_defaults_temperature_zero():
    # 只检查默认值，不实例化（实例化会加载模型）
    import inspect

    sig = inspect.signature(HuggingFaceBackend.__init__)
    assert sig.parameters["temperature"].default == 0.0


@pytest.mark.skipif(_HAS_HF, reason="torch/transformers 已安装，跳过缺依赖报错测试")
def test_hf_raises_clear_error_without_deps():
    """未安装 torch/transformers 时应给出清晰的 ImportError（不会加载模型）。"""
    with pytest.raises(ImportError, match="transformers"):
        HuggingFaceBackend(model_name="some/model")
