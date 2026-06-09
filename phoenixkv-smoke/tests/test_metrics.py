"""metrics 模块单元测试。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import metrics  # noqa: E402
from phoenixkv_smoke.retrieval import RetrievedChunk  # noqa: E402


# --- normalize_answer --------------------------------------------------------

def test_normalize_answer_basic():
    assert metrics.normalize_answer("  Hello,  World  ") == "hello world"
    assert metrics.normalize_answer("$1,200") == "1200"
    assert metrics.normalize_answer("Nimbus Robotics") == "nimbus robotics"


# --- exact_match: number -----------------------------------------------------

def test_number_strips_comma_dollar_space():
    assert metrics.exact_match("$1,200", "1200", "number")
    assert metrics.exact_match("1 200", "1200", "number")
    assert metrics.exact_match("the balance is 1,200 dollars", "1200", "number")


def test_number_wrong():
    assert not metrics.exact_match("999", "1200", "number")


# --- exact_match: date -------------------------------------------------------

def test_date_contains_match():
    assert metrics.exact_match("The deadline is 2027-04-18.", "2027-04-18", "date")


def test_date_wrong():
    assert not metrics.exact_match("2027-04-19", "2027-04-18", "date")


# --- exact_match: code_symbol ------------------------------------------------

def test_code_symbol_with_and_without_parens():
    assert metrics.exact_match("compute_delta_cache()", "compute_delta_cache", "code_symbol")
    assert metrics.exact_match("compute_delta_cache", "compute_delta_cache()", "code_symbol")
    assert metrics.exact_match("call compute_delta_cache() now", "compute_delta_cache", "code_symbol")


def test_code_symbol_wrong():
    assert not metrics.exact_match("other_fn()", "compute_delta_cache", "code_symbol")


# --- exact_match: entity / preference ----------------------------------------

def test_entity_lowercase_contains():
    assert metrics.exact_match("I work at NIMBUS Robotics", "Nimbus Robotics", "entity")


def test_preference_lowercase_contains():
    assert metrics.exact_match("I like OAT MILK please", "oat milk", "preference")


def test_entity_wrong():
    assert not metrics.exact_match("I work at Vega Analytics", "Nimbus Robotics", "entity")


def test_empty_answer_is_false():
    assert not metrics.exact_match("anything", "", "entity")


# --- retrieval_hit -----------------------------------------------------------

def test_retrieval_hit_with_strings():
    chunks = ["unrelated", "the access code is 7391", "filler"]
    assert metrics.retrieval_hit(chunks, "7391")
    assert not metrics.retrieval_hit(chunks, "0000")


def test_retrieval_hit_with_retrievedchunk_objects():
    chunks = [
        RetrievedChunk(0, "totally unrelated", 0.0),
        RetrievedChunk(1, "Note: the access code is 7391.", 0.9),
    ]
    assert metrics.retrieval_hit(chunks, "7391")


def test_retrieval_hit_empty():
    assert not metrics.retrieval_hit([], "7391")


# --- extra_tokens ------------------------------------------------------------

def test_extra_tokens_positive():
    phoenix = "a b c d e f"   # 6 tokens
    sliding = "a b c"         # 3 tokens
    assert metrics.extra_tokens(phoenix, sliding) == 3


def test_extra_tokens_can_be_negative():
    assert metrics.extra_tokens("a b", "a b c d") == -2
