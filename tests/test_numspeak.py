"""Digits used as sounds are written out; numbers, units and model names are left alone."""
import pytest

from numspeak import speak_numbers


@pytest.mark.parametrize("text, want", [
    ("gaya3 evide", "gayathri evide"),
    ("njan 3ssur poyi", "njan thrissur poyi"),
    ("sav3 vannu", "savithri vannu"),            # after a consonant the name keeps its vowel
    ("pa3ka vaayichu", "pathrika vaayichu"),
    ("2day varumo", "today varumo"),
    ("b4 nee vannu", "before nee vannu"),
    ("gr8 aayi", "great aayi"),
    ("any1 undo", "anyone undo"),
    ("Gaya3, evide?", "gayathri, evide?"),
])
def test_sound_digits_are_written_out(text, want):
    assert speak_numbers(text) == want


@pytest.mark.parametrize("text", ["njan 5 manikku varum", "ente number 9876543210 aanu", "5:30 nu varam", "10am nu",
                                  "4g illa", "mp3 song", "ps5 vangi", "1st rank", "100rs tharu", "covid19", "h1n1 vannu", "suddha rishabham(ri2)"])
def test_numbers_units_and_names_stay(text):
    assert speak_numbers(text) == text


def test_translator_converts_before_the_model():
    from translate import Translator
    tr = Translator.__new__(Translator)
    tr.kind, tr.tasks, tr.guard, tr.speak = "tiny", ("clean", "ml"), False, True
    seen = []
    tr._tiny = lambda chunk, task: seen.extend(chunk) or list(chunk)
    tr.translate(["gaya3 vannu", "njan 5 manikku varum"], "clean")
    assert seen == ["gayathri vannu", "njan 5 manikku varum"]
