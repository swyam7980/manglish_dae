"""The online translators' budget guard. No network."""
import pytest


def test_online_translator_stops_before_going_over_budget(monkeypatch):
    import online_mt
    monkeypatch.setenv("GOOGLE_TRANSLATE_KEY", "test")
    tr = online_mt.OnlineTranslator("google", max_month_chars=10)
    calls = []
    tr._call = lambda chunk: calls.append(chunk) or [t.upper() for t in chunk]
    assert tr.translate(["abc", "", "abc", "de"]) == ["ABC", "", "ABC", "DE"]
    assert calls == [["abc", "de"]] and tr.used() == 5  # repeats and blanks are not paid for
    assert tr.translate(["abc"]) == ["ABC"] and len(calls) == 1  # cached
    with pytest.raises(online_mt.BudgetError):
        tr.translate(["123456"])
    assert len(calls) == 1
