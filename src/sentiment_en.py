"""Sentiment of the final English: a ready-made social-media model, not one we train.

cardiffnlp/twitter-roberta-base-sentiment-latest (Loureiro et al., 2022, TimeLMs; CC BY 4.0): RoBERTa-base trained on
about 124M tweets and fine-tuned on TweetEval sentiment. Labels: negative, neutral, positive.

    python src/sentiment_en.py "This movie is super!" "I hate waiting"
    python src/sentiment_en.py --eval          # accuracy on DravidianCodeMix's human-labelled Manglish comments

--eval sends the Malayalam test comments of DravidianCodeMix (Chakravarthi et al., 2021; CC BY 4.0; put
mal_full_sentiment_test.csv in data/raw/dravidiancodemix/DravidianCodeMix/) through our English pipeline and compares
this model's label on the English with the human label (unknown_state counts as neutral; Mixed_feelings has no
counterpart in a three-way model and is reported apart). Output: results/ours_en/sentiment.{json,md}.
"""
import argparse
import json
import re
import sys

import deps_mt  # noqa: F401  (must come before transformers)
import torch

from config import RAW_DIR, RES_DIR

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABELS = ("negative", "neutral", "positive")
DCM_TEST = RAW_DIR / "dravidiancodemix" / "DravidianCodeMix" / "mal_full_sentiment_test.csv"
DCM_LABELS = {"Positive": "positive", "Negative": "negative", "unknown_state": "neutral", "Mixed_feelings": "mixed"}


def tweet_form(text):
    """The model was trained with user names and links masked as @user and http."""
    return " ".join("@user" if w.startswith("@") and len(w) > 1 else "http" if w.startswith("http") else w
                    for w in text.split())


class EnglishSentiment:
    def __init__(self, device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(self.dev).eval()
        self.names = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]

    @torch.no_grad()
    def predict(self, texts, batch=64):
        """[{"label": ..., "score": ..., "scores": {label: p}}] in input order; blank text is neutral."""
        out = []
        for k in range(0, len(texts), batch):
            chunk = [tweet_form(t) or "." for t in texts[k:k + batch]]
            x = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.dev)
            p = self.model(**x).logits.float().softmax(-1).cpu().tolist()
            for row in p:
                scores = dict(zip(self.names, (round(v, 4) for v in row)))
                best = max(scores, key=scores.get)
                out.append({"label": best, "score": scores[best], "scores": scores})
        return out


EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"  # MIT; GoEmotions (Demszky et al., 2020), 58k Reddit comments
EMOTION_MIN = 0.30   # an emotion is shown when its probability reaches this (the labels are independent)
EMOTION_TOP = 3


class EnglishEmotion:
    """GoEmotions' 28 labels (admiration ... surprise, neutral), several per sentence allowed."""

    def __init__(self, device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(EMOTION_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL).to(self.dev).eval()
        self.names = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.no_grad()
    def predict(self, texts, batch=64, min_p=EMOTION_MIN, top=EMOTION_TOP):
        """[[(emotion, p), ...]] per text: up to `top` emotions at or above min_p, strongest first; neutral only when
        no other emotion qualifies; the single strongest label when nothing does."""
        out = []
        for k in range(0, len(texts), batch):
            chunk = [tweet_form(t) or "." for t in texts[k:k + batch]]
            x = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.dev)
            for row in torch.sigmoid(self.model(**x).logits.float()).cpu().tolist():
                ranked = sorted(zip(self.names, (round(v, 4) for v in row)), key=lambda e: -e[1])
                keep = [e for e in ranked if e[1] >= min_p and e[0] != "neutral"][:top]
                out.append(keep or [ranked[0]])
        return out


def describe(sentiment, emotions):
    """'positive 92% · love 81%, gratitude 40%' for one sentence."""
    return f"{sentiment['label']} {sentiment['score']:.0%} · " + ", ".join(f"{e} {p:.0%}" for e, p in emotions)


def read_dcm_test():
    """[(Manglish comment, label)]: Latin-script comments only, not-malayalam dropped."""
    rows = []
    for line in open(DCM_TEST, encoding="utf-8"):
        line = line.strip().rstrip(";")
        if ";" not in line:
            continue
        text, label = line.rsplit(";", 1)
        text = re.sub(r"\s+", " ", text).strip()
        if label in DCM_LABELS and text and not re.search("[ഀ-ൿ]", text) and re.search("[A-Za-z]", text):
            rows.append((text, DCM_LABELS[label]))
    return rows


def scores(gold, pred, labels=LABELS):
    pairs = [(g, p) for g, p in zip(gold, pred) if g in labels]
    per = {}
    for c in labels:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        per[c] = {"f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0, "support": sum(g == c for g, _ in pairs)}
    return {"n": len(pairs), "accuracy": round(sum(g == p for g, p in pairs) / max(1, len(pairs)), 4),
            "macro_f1": round(sum(v["f1"] for v in per.values()) / len(per), 4), "per_class": per}


def evaluate(batch=16, beams=5):
    from pipeline import EnglishPipeline
    rows = read_dcm_test()
    texts, gold = [t for t, _ in rows], [g for _, g in rows]
    pipe = EnglishPipeline(beams=beams)
    script, english = pipe.translate(texts, batch)
    del pipe
    torch.cuda.empty_cache()
    preds = EnglishSentiment().predict(english)
    labels = [p["label"] for p in preds]
    res = {"model": MODEL, "test": "DravidianCodeMix Malayalam test, Latin-script comments",
           "pipeline": "Manglish-Tiny -> Malayalam script -> IndicTrans2 1B (beam %d) -> English" % beams,
           "rows": len(rows), "three_way": scores(gold, labels),
           "mixed_feelings": {"n": gold.count("mixed"),
                              "predicted": {c: sum(g == "mixed" and p == c for g, p in zip(gold, labels)) for c in LABELS}},
           "majority_class": scores(gold, ["positive"] * len(gold))}
    out = RES_DIR / "ours_en"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sentiment.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(out / "sentiment_preds.jsonl", "w", encoding="utf-8") as f:
        for t, s, e, g, p in zip(texts, script, english, gold, preds):
            f.write(json.dumps({"text": t, "script": s, "english": e, "gold": g, "pred": p["label"], "score": p["score"]},
                               ensure_ascii=False) + "\n")
    t3, m = res["three_way"], res["majority_class"]
    md = [f"# Sentiment of the final English ({MODEL})", "",
          f"{res['test']}: {t3['n']} comments with a positive, negative or neutral human label, sent through "
          f"{res['pipeline']}.", "", "| | accuracy | macro-F1 |", "|---|---|---|",
          f"| Cardiff Twitter RoBERTa on our English | {t3['accuracy']:.3f} | {t3['macro_f1']:.3f} |",
          f"| always positive | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |", "",
          "F1 per class: " + ", ".join(f"{c} {v['f1']:.2f} ({v['support']})" for c, v in t3["per_class"].items()), "",
          f"The {res['mixed_feelings']['n']} mixed-feelings comments were labelled: " +
          ", ".join(f"{c} {n}" for c, n in res["mixed_feelings"]["predicted"].items()) + "."]
    (out / "sentiment.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args(argv)
    if a.eval:
        return evaluate()
    sys.stdout.reconfigure(encoding="utf-8")
    for t, s, e in zip(a.text, EnglishSentiment().predict(a.text), EnglishEmotion().predict(a.text)):
        print(f"{t}\t{describe(s, e)}")


if __name__ == "__main__":
    main()
