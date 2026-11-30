"""Conversational Malayalam-English pairs from movie subtitles, in the same form as en_data.py's pairs.

Source: OPUS OpenSubtitles v2024 en-ml (Lison and Tiedemann, 2016; www.opensubtitles.org), unzipped to
data/raw/opus/OpenSubtitles/. Much of its Malayalam was converted from old font encodings and lost its vowel signs or
spaces ("ഞൻഅഞ്ചണ്ണഎണ്ണുന്നു"), so a line is kept only when at least KNOWN_MIN of its words occur in the Malayalam of
the clean pairs (ours_en_train.jsonl). Stage directions ("[SINGING]", "(sobs)") and dialogue dashes are removed, IN22
and the script test sentences are kept out, and every Malayalam word gets its Manglish spellings from Dakshina's
lexicon, exactly as en_data.py does.

    python src/subs_data.py            # -> data/processed/ours_subs_train.jsonl (+ .stats.json)

Each row also says whether its English looks like a translation of its Malayalam (`aligned`: a sensible length ratio
and no stage direction left); the script model uses every row, the translator fine-tune only aligned ones.
"""
import argparse
import json
import random
import re
from collections import Counter

from config import PROC_DIR, RAW_DIR, SEED
from en_data import (MALAYALAM, MAX_ROMAN, MIN_WORDS, key, load_lexicon, ml_words, norm_en, norm_ml, read_in22,
                     render, tokenise)
from extra_data import read_jsonl

SUBS = RAW_DIR / "opus" / "OpenSubtitles"
KNOWN_MIN = 0.8
ML_WORD = re.compile("[ഀ-ൿ‌‍]+")
STAGE = re.compile(r"\[[^\]]*\]|\([^)]*\)|♪")
RATIO = (0.35, 2.5)  # Malayalam / English character-length ratio for a pair to count as aligned


def tidy(s):
    s = STAGE.sub(" ", s)
    s = re.sub(r"^\s*-\s*", "", s)
    s = re.sub(r"\s+-\s+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build(seed=SEED, dakshina=RAW_DIR / "dakshina_dataset_v1.0.tar"):
    clean = read_jsonl(PROC_DIR / "ours_en_train.jsonl")
    vocab = Counter(w for r in clean for w in ML_WORD.findall(r["ml"]))
    banned = {key(x) for rows in read_in22(RAW_DIR).values() for pair in rows for x in pair}
    banned |= {key(norm_ml(r["native"])) for r in read_jsonl(PROC_DIR / "ours_ml_test.jsonl")}
    banned |= {key(r["ml"]) for r in clean}  # already a training pair
    dictionary = json.loads((PROC_DIR / "ours_en_dictionary.json").read_text(encoding="utf-8"))
    lex = load_lexicon(dakshina)
    en_lines = (SUBS / "OpenSubtitles.en-ml.en").read_text(encoding="utf-8").split("\n")
    ml_lines = (SUBS / "OpenSubtitles.en-ml.ml").read_text(encoding="utf-8").split("\n")
    stats, seen, rows = Counter(), set(), []
    rng = random.Random(f"{seed}-subs")
    for en_raw, ml_raw in zip(en_lines, ml_lines):
        stats["read"] += 1
        en, ml = norm_en(tidy(en_raw)), norm_ml(tidy(ml_raw))
        words = ML_WORD.findall(ml)
        if not MALAYALAM.search(ml) or re.search(r"[A-Za-z]", ml) or not re.search(r"[A-Za-z]", en):
            stats["dropped_script"] += 1
            continue
        if len(ml_words(ml)) < MIN_WORDS or sum(vocab[w] > 0 for w in words) < KNOWN_MIN * len(words):
            stats["dropped_short_or_broken"] += 1
            continue
        if key(ml) in banned or key(en) in banned:
            stats["dropped_test_or_known"] += 1
            continue
        if key(ml) in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key(ml))
        toks = tokenise(en, ml, lex, dictionary)
        if len(render(toks, rng)) > MAX_ROMAN:
            stats["dropped_long"] += 1
            continue
        ratio = len(ml) / max(1, len(en))
        aligned = RATIO[0] <= ratio <= RATIO[1] and not STAGE.search(en_raw) and len(en.split()) >= 2
        rows.append({"ml": ml, "en": en, "source": "opensubtitles", "aligned": aligned, "toks": toks})
    stats["kept"], stats["aligned"] = len(rows), sum(r["aligned"] for r in rows)
    return rows, dict(stats)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    rows, stats = build()
    with open(PROC_DIR / "ours_subs_train.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (PROC_DIR / "ours_subs_train.stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
