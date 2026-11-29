"""Mood head, its data reader and the online translators' budget guard. CPU only, no downloads, no network."""
import pytest
import torch


def test_dcm_reader_keeps_manglish_and_maps_labels(monkeypatch, tmp_path):
    import mood_data
    d = tmp_path / "dcm"
    d.mkdir()
    (d / "mal_full_sentiment_train.csv").write_text(
        "kidu padam;Positive;\nidhu mosham; valare;Negative;\nനല്ല പടം;Positive;\nsuper;not-malayalam;\n"
        "trailer kollam;unknown_state;\n🥰🥰;Positive;\n", encoding="utf-8")
    monkeypatch.setattr(mood_data, "DCM_DIR", d)
    assert mood_data.read_dcm("train") == [("kidu padam", "positive"), ("idhu mosham; valare", "negative"),
                                           ("trailer kollam", "neutral")]


def test_silver_emotion_groups_and_threshold():
    from mood_data import silver_emotion
    assert silver_emotion({"love": 0.2, "desire": 0.6, "joy": 0.5})[0] == "love"
    assert silver_emotion({"annoyance": 0.4, "neutral": 0.9})[0] == "anger"  # a likely emotion beats neutral
    assert silver_emotion({"joy": 0.1, "neutral": 0.6})[0] == "neutral"
    assert silver_emotion({"joy": 0.1, "neutral": 0.2})[0] is None  # too unsure: no emotion label


def test_f1_report_skips_unlabelled_rows():
    from mood import IGNORE, f1_report
    r = f1_report([0, 1, IGNORE, 1], [0, 0, 1, 1], ("a", "b"))
    assert r["n"] == 3 and r["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["per_class"]["a"]["f1"] == pytest.approx(2 / 3, abs=1e-3) and r["per_class"]["b"]["f1"] == pytest.approx(2 / 3, abs=1e-3)


def test_mood_head_ignores_padding():
    from mood import MoodHead
    torch.manual_seed(0)
    head = MoodHead(d=16, heads=2, ff=32, dropout=0.0).eval()
    mem = torch.randn(1, 5, 16)
    padded = torch.cat([mem, torch.randn(1, 3, 16)], 1)
    pad = torch.tensor([[False] * 5 + [True] * 3])
    s1, e1 = head(mem)
    s2, e2 = head(padded, pad)
    assert s1.shape == (1, 4) and e1.shape == (1, 7)
    assert torch.allclose(s1, s2, atol=1e-5) and torch.allclose(e1, e2, atol=1e-5)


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
