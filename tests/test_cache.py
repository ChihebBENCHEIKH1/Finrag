"""Prompt-hash cache: hit/miss behavior and key stability."""

from finrag.cache import cached_generate, request_key


def test_key_is_stable_and_param_sensitive():
    k1 = request_key("m", "prompt", {"temperature": 0.0, "b": 1})
    k2 = request_key("m", "prompt", {"b": 1, "temperature": 0.0})  # order-insensitive
    k3 = request_key("m", "prompt", {"temperature": 0.5, "b": 1})
    k4 = request_key("m", "prompt2", {"temperature": 0.0, "b": 1})
    assert k1 == k2
    assert k1 != k3
    assert k1 != k4


def test_miss_calls_once_then_hits(tmp_path):
    calls = {"n": 0}

    def fake_call():
        calls["n"] += 1
        return "hello", {"tok_in": 10, "tok_out": 2}

    t1, u1, hit1 = cached_generate("m", "p", {"t": 0}, fake_call, cache_dir=tmp_path)
    t2, u2, hit2 = cached_generate("m", "p", {"t": 0}, fake_call, cache_dir=tmp_path)
    assert (t1, hit1) == ("hello", False)
    assert (t2, hit2) == ("hello", True)
    assert u2 == u1
    assert calls["n"] == 1, "second lookup must not re-call the model"
    assert len(list(tmp_path.glob("*.json"))) == 1
