"""Build the sentiment + emotion data for Manglish-Tiny's mood head.

Sentiment labels are human ones: DravidianCodeMix (Chakravarthi et al., 2021; CC BY 4.0, zenodo.org/record/4750858),
Malayalam-English YouTube comments marked Positive / Negative / Mixed_feelings / unknown_state / not-malayalam.
We keep the comments typed in Latin letters (Manglish), drop not-malayalam, and call unknown_state "neutral".

No Manglish emotion dataset exists, so emotion labels are silver: each comment goes through our English pipeline
(Tiny -> Malayalam script -> IndicTrans2) and the English is scored by an open GoEmotions classifier
(SamLowe/roberta-base-go_emotions, MIT). Its 28 labels are grouped into 7 emotions (EMOTION_GROUPS); a comment gets
the strongest non-neutral group when it scores at least MIN_EMOTION_SCORE, else "neutral" (see silver_emotion).

Put DravidianCodeMix-2020.zip's DravidianCodeMix/mal_full_sentiment_{train,dev,test}.csv in
data/raw/dravidiancodemix/DravidianCodeMix/. Output: data/processed/mood_{train,dev,test}.jsonl.
"""
import argparse
import json
import re

from config import PROC_DIR, RAW_DIR

SENTIMENTS = ("positive", "negative", "mixed", "neutral")
SENTIMENT_MAP = {"Positive": "positive", "Negative": "negative", "Mixed_feelings": "mixed", "unknown_state": "neutral"}
EMOTIONS = ("joy", "love", "sadness", "anger", "fear", "surprise", "neutral")
EMOTION_GROUPS = {
    "joy": ("joy", "amusement", "excitement", "gratitude", "pride", "optimism", "relief", "admiration", "approval"),
    "love": ("love", "desire", "caring"),
    "sadness": ("sadness", "grief", "disappointment", "remorse", "embarrassment"),
    "anger": ("anger", "annoyance", "disgust", "disapproval"),
    "fear": ("fear", "nervousness"),
    "surprise": ("surprise", "realization", "confusion", "curiosity"),
    "neutral": ("neutral",),
}
MIN_EMOTION_SCORE = 0.25
EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"
DCM_DIR = RAW_DIR / "dravidiancodemix" / "DravidianCodeMix"
MALAYALAM = re.compile("[ഀ-ൿ]")


def read_dcm(split):
    """[(text, sentiment)] for the Latin-script, Malayalam comments of one split. Lines are 'text;label;' and the
    text itself may hold semicolons, so the label is whatever follows the last one."""
    rows = []
    for line in open(DCM_DIR / f"mal_full_sentiment_{split}.csv", encoding="utf-8"):
        line = line.strip().rstrip(";")
        if ";" not in line:
            continue
        text, label = line.rsplit(";", 1)
        text = re.sub(r"\s+", " ", text).strip()
        if label in SENTIMENT_MAP and text and not MALAYALAM.search(text) and re.search("[A-Za-z]", text):
            rows.append((text, SENTIMENT_MAP[label]))
    return rows


def group_scores(scores):
    """{GoEmotions label: probability} -> {our emotion: max probability over its labels}."""
    return {g: max(scores.get(l, 0.0) for l in labels) for g, labels in EMOTION_GROUPS.items()}


def silver_emotion(scores):
    """The strongest real emotion when it reaches MIN_EMOTION_SCORE (GoEmotions leans to "neutral" on rough machine
    translations, so neutral wins only when no emotion is that likely), else neutral when it reaches the same score,
    else no label."""
    g = group_scores(scores)
    best = max((e for e in g if e != "neutral"), key=g.get)
    if g[best] >= MIN_EMOTION_SCORE:
        return best, round(g[best], 4)
    return ("neutral" if g["neutral"] >= MIN_EMOTION_SCORE else None), round(g["neutral"], 4)


def score_emotions(english, batch=64, device=None):
    import deps_mt  # noqa: F401
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(EMOTION_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL).to(dev).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    out = []
    for k in range(0, len(english), batch):
        x = tok(english[k:k + batch], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        with torch.no_grad():
            p = torch.sigmoid(model(**x).logits).float().cpu().tolist()
        out += [dict(zip(names, row)) for row in p]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--beams", type=int, default=1, help="translator beams (labels only need the gist)")
    a = ap.parse_args(argv)
    from pipeline import EnglishPipeline
    splits = {s: read_dcm(s) for s in ("train", "dev", "test")}
    cache = PROC_DIR / "mood_english_cache.json"
    done = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = sorted({t for rows in splits.values() for t, _ in rows} - set(done))
    if todo:
        pipe = EnglishPipeline(beams=a.beams)
        for k in range(0, len(todo), 512):
            part = todo[k:k + 512]
            script, english = pipe.translate(part, a.batch)
            done.update({t: [s, e] for t, s, e in zip(part, script, english)})
            cache.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            print(f"translated {min(k + 512, len(todo))}/{len(todo)}", flush=True)
        del pipe
    texts = sorted({t for rows in splits.values() for t, _ in rows})
    scores = dict(zip(texts, score_emotions([done[t][1] for t in texts])))
    stats = {}
    for split, rows in splits.items():
        path = PROC_DIR / f"mood_{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for text, sentiment in rows:
                emotion, conf = silver_emotion(scores[text])
                f.write(json.dumps({"text": text, "script": done[text][0], "english": done[text][1],
                                    "sentiment": sentiment, "emotion": emotion, "emotion_score": conf,
                                    "emotion_scores": {k: round(v, 4) for k, v in group_scores(scores[text]).items()}},
                                   ensure_ascii=False) + "\n")
        rows_out = [json.loads(l) for l in open(path, encoding="utf-8")]
        stats[split] = {"rows": len(rows_out),
                        "sentiment": {s: sum(r["sentiment"] == s for r in rows_out) for s in SENTIMENTS},
                        "emotion": {e: sum(r["emotion"] == e for r in rows_out) for e in EMOTIONS + (None,)}}
    stats["emotion"] = {"model": EMOTION_MODEL, "groups": EMOTION_GROUPS, "min_score": MIN_EMOTION_SCORE}
    (PROC_DIR / "mood.stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "emotion"}, indent=2, default=str))


PAIR_EMOTION_MIN = 0.5    # everyday rows keep an emotion only when GoEmotions is this sure on the human English
PAIR_NEUTRAL_MIN = 0.7
PAIR_PER_EMOTION = 4000   # cap per emotion, so the many neutral government / health sentences do not swamp the rest
POSITIVE, NEGATIVE = ("joy", "love"), ("sadness", "anger", "fear")


def pair_labels(g):
    """(sentiment, emotion) for an everyday pair from grouped GoEmotions scores on its human English, or None.
    Sentiment follows the emotion when it is clear: joy / love positive, sadness / anger / fear negative,
    neutral neutral; surprise gets no sentiment, and nothing here is labelled "mixed"."""
    best = max((e for e in g if e != "neutral"), key=g.get)
    if g[best] >= PAIR_EMOTION_MIN:
        pos, neg = max(g[e] for e in POSITIVE), max(g[e] for e in NEGATIVE)
        sentiment = ("positive" if best in POSITIVE and neg < 0.2 else
                     "negative" if best in NEGATIVE and pos < 0.2 else None)
        return sentiment, best
    if g["neutral"] >= PAIR_NEUTRAL_MIN and g[best] < 0.2:
        return "neutral", "neutral"
    return None


def build_pairs(seed=42):
    """Everyday sentences for the mood head: the Manglish side of ours_en_train.jsonl (one Dakshina spelling per word,
    as en_data.render writes it) with silver labels from its human English. -> mood_pairs_{train,dev,test}.jsonl."""
    import random
    from en_data import render
    rows = [json.loads(l) for l in open(PROC_DIR / "ours_en_train.jsonl", encoding="utf-8")]
    g = [group_scores(s) for s in score_emotions([r["en"] for r in rows], batch=128)]
    rng = random.Random(seed)
    by = {}
    for r, sc in zip(rows, g):
        lab = pair_labels(sc)
        if lab:
            by.setdefault(lab[1], []).append((r, lab, sc))
    picked = []
    for e, items in by.items():
        rng.shuffle(items)
        picked += items[:PAIR_PER_EMOTION]
    rng.shuffle(picked)
    n = len(picked)
    parts = {"test": picked[: n // 20], "dev": picked[n // 20: n // 10], "train": picked[n // 10:]}
    stats = {}
    for split, items in parts.items():
        with open(PROC_DIR / f"mood_pairs_{split}.jsonl", "w", encoding="utf-8") as f:
            for r, (sentiment, emotion), sc in items:
                f.write(json.dumps({"text": render(r["toks"], rng), "english": r["en"], "source": r["source"],
                                    "sentiment": sentiment, "emotion": emotion,
                                    "emotion_scores": {k: round(v, 4) for k, v in sc.items()}}, ensure_ascii=False) + "\n")
        stats[split] = {"rows": len(items), "emotion": {e: sum(x[1][1] == e for x in items) for e in EMOTIONS},
                        "sentiment": {s: sum(x[1][0] == s for x in items) for s in SENTIMENTS + (None,)}}
    stats["available"] = {e: len(v) for e, v in by.items()}
    (PROC_DIR / "mood_pairs.stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    import sys
    if "--pairs" in sys.argv:
        build_pairs()
    else:
        main()
