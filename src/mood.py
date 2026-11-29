"""Mood head for Manglish-Tiny: sentiment (positive / negative / mixed / neutral) and emotion (joy, love, sadness,
anger, fear, surprise, neutral) read off the script model's encoder.

The Tiny encoder is frozen, so the script and cleaning outputs stay exactly as they were; the head adds one
transformer layer, pooling and two small classifiers (about 2M parameters). It reads the encoder with the ml task
token, the same pass the script step makes, and keeps the sentence's own punctuation ("!!!", "?") because it
carries feeling.

    python src/mood_data.py && python src/mood_data.py --pairs   # comments + everyday sentences (see mood_data.py)
    python src/mood.py train --pairs              # writes outputs/ours_tiny_dialect/{mood.pt, mood_config.json}
    python src/mood.py eval [--hand data/mood_hand.csv]   # -> results/ours_mood/{mood.json, mood.md}
    python src/mood.py export                     # mood.int8.onnx + mood_config.json in outputs/ours_tiny_dialect/onnx
    python src/mood.py predict "enikku ishtayi" "valare mosham"

A character n-gram logistic regression trained on the same rows is the baseline, so the scores have a yardstick.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from config import OUT_DIR, PROC_DIR, RES_DIR, SEED
from mood_data import EMOTIONS, SENTIMENTS
from tiny_model import EncoderLayer, PAD, load_tiny, pad_batch

TINY_TAG = "ours_tiny_dialect"
EPOCHS, BATCH, LR = 20, 64, 5e-4
IGNORE = -100


class MoodHead(nn.Module):
    """Encoder memory (B, S, d) -> (sentiment logits, emotion logits)."""

    def __init__(self, d, heads, ff, dropout=0.1, n_sent=len(SENTIMENTS), n_emo=len(EMOTIONS)):
        super().__init__()
        self.layer, self.norm = EncoderLayer(d, heads, ff, dropout), nn.LayerNorm(d)
        self.mix = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout))
        self.sentiment, self.emotion = nn.Linear(d, n_sent), nn.Linear(d, n_emo)

    def forward(self, memory, pad=None):
        bias = None if pad is None else pad[:, None, None, :].float() * -1e9
        h = self.norm(self.layer(memory, bias))
        keep = torch.ones_like(h[..., :1]) if pad is None else (~pad).unsqueeze(-1).float()
        mean = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        mx = (h + (keep - 1) * 1e4).max(1).values
        z = self.mix(torch.cat([mean, mx], -1))
        return self.sentiment(z), self.emotion(z)


class MoodOnnx(nn.Module):
    """ONNX wrapper: memory of one sentence (no padding) -> (sentiment probabilities, emotion probabilities)."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, memory):
        s, e = self.head(memory)
        return s.softmax(-1), e.softmax(-1)


def augment(text, rng):
    """A training copy in another spelling: casual (dialect), phonetic, or noisy typing; half stay as written."""
    from noise import corrupt, dialect_variants, phonetic_variants
    r = rng.random()
    if r < 0.5:
        return text
    if r < 0.7:
        return dialect_variants(text, rng)
    if r < 0.85:
        return phonetic_variants(text, rng)
    return corrupt(text, rng)


def prep(text):
    return " ".join(text.strip().lower().split())


class Mood:
    """Loaded Tiny encoder + mood head. predict(texts) -> [{"sentiment": ..., "emotion": ..., scores}]."""

    def __init__(self, tag=TINY_TAG, folder=None, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        folder = Path(folder or OUT_DIR / tag)
        self.tiny, self.vocab, self.cfg = load_tiny(folder, self.dev)
        mcfg = json.loads((folder / "mood_config.json").read_text(encoding="utf-8"))
        self.head = MoodHead(**mcfg["arch"]).to(self.dev).eval()
        self.head.load_state_dict(torch.load(folder / "mood.pt", map_location=self.dev))

    @torch.no_grad()
    def probs(self, texts, batch=64):
        out_s, out_e = [], []
        for k in range(0, len(texts), batch):
            s, e = head_logits(self.tiny, self.head, self.vocab, self.cfg, texts[k:k + batch], self.dev)
            out_s.append(s.softmax(-1).cpu())
            out_e.append(e.softmax(-1).cpu())
        return torch.cat(out_s), torch.cat(out_e)

    def predict(self, texts):
        if not texts:
            return []
        s, e = self.probs([prep(t) for t in texts])
        return [{"sentiment": SENTIMENTS[int(a.argmax())], "emotion": EMOTIONS[int(b.argmax())],
                 "sentiment_scores": dict(zip(SENTIMENTS, map(lambda v: round(float(v), 4), a))),
                 "emotion_scores": dict(zip(EMOTIONS, map(lambda v: round(float(v), 4), b)))} for a, b in zip(s, e)]


def encode(tiny, vocab, cfg, texts, dev):
    src = pad_batch([vocab.encode_src(t, "ml", cfg["max_src"]) for t in texts]).to(dev)
    pad = src.eq(PAD)
    with torch.no_grad():
        mem = tiny.encode(src, pad)
    return mem, pad


def head_logits(tiny, head, vocab, cfg, texts, dev):
    mem, pad = encode(tiny, vocab, cfg, texts, dev)
    return head(mem, pad)


def read_rows(split, name="mood"):
    """mood_<split>.jsonl (DravidianCodeMix) or, with name="mood_pairs", the everyday sentences from mood_data --pairs."""
    rows = [json.loads(l) for l in open(PROC_DIR / f"{name}_{split}.jsonl", encoding="utf-8")]
    for r in rows:
        r["x"] = prep(r["text"])
        r["s"] = SENTIMENTS.index(r["sentiment"]) if r["sentiment"] else IGNORE
        r["e"] = EMOTIONS.index(r["emotion"]) if r["emotion"] else IGNORE
    return rows


def f1_report(gold, pred, labels):
    """accuracy, macro F1 and per-class F1 over the rows with a gold label."""
    pairs = [(g, p) for g, p in zip(gold, pred) if g != IGNORE]
    per = {}
    for i, name in enumerate(labels):
        tp = sum(g == i and p == i for g, p in pairs)
        fp = sum(g != i and p == i for g, p in pairs)
        fn = sum(g == i and p != i for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[name] = {"f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                     "support": sum(g == i for g, _ in pairs)}
    present = [v["f1"] for v in per.values() if v["support"]]
    return {"n": len(pairs), "accuracy": round(sum(g == p for g, p in pairs) / max(1, len(pairs)), 4),
            "macro_f1": round(sum(present) / max(1, len(present)), 4), "per_class": per}


def class_weights(ids, n):
    """Inverse-sqrt frequency weights, so the small classes (mixed, fear) are not ignored."""
    c = Counter(i for i in ids if i != IGNORE)
    w = torch.tensor([1 / math.sqrt(max(1, c[i])) for i in range(n)])
    return w / w.mean()


def train(a):
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    folder = OUT_DIR / a.tag
    tiny, vocab, cfg = load_tiny(folder, dev)
    for p in tiny.parameters():
        p.requires_grad_(False)
    arch = {"d": cfg["arch"]["d_model"], "heads": cfg["arch"]["heads"], "ff": cfg["arch"]["ff"], "dropout": a.dropout}
    head = MoodHead(**arch).to(dev)
    tr, dv = read_rows("train"), read_rows("dev")
    if a.pairs:
        tr += read_rows("train", "mood_pairs")
        dv_pairs = read_rows("dev", "mood_pairs")
    crit_s = nn.CrossEntropyLoss(weight=class_weights([r["s"] for r in tr], len(SENTIMENTS)).to(dev),
                                 ignore_index=IGNORE, label_smoothing=0.05)
    crit_e = nn.CrossEntropyLoss(weight=class_weights([r["e"] for r in tr], len(EMOTIONS)).to(dev),
                                 ignore_index=IGNORE, label_smoothing=0.05)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.05)
    total = a.epochs * math.ceil(len(tr) / a.batch)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    best, history, t0 = -1.0, [], time.time()
    for ep in range(a.epochs):
        head.train()
        idx = list(range(len(tr)))
        rng.shuffle(idx)
        run = 0.0
        for k in range(0, len(idx), a.batch):
            b = [tr[i] for i in idx[k:k + a.batch]]
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                xs = [augment(r["x"], rng) if a.aug else r["x"] for r in b]
                s, e = head_logits(tiny, head, vocab, cfg, xs, dev)
            ys = torch.tensor([r["s"] for r in b], device=dev)
            ye = torch.tensor([r["e"] for r in b], device=dev)
            loss = (crit_s(s.float(), ys) if ys.ne(IGNORE).any() else 0.0) + \
                (crit_e(e.float(), ye) if ye.ne(IGNORE).any() else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * len(b)
        rs, re_ = evaluate(tiny, head, vocab, cfg, dv, dev)
        score = (rs["macro_f1"] + re_["macro_f1"]) / 2
        if a.pairs:  # the everyday dev rows count as much as the comments
            ps, pe = evaluate(tiny, head, vocab, cfg, dv_pairs, dev)
            score = (score + (ps["macro_f1"] + pe["macro_f1"]) / 2) / 2
        history.append({"epoch": ep + 1, "train_loss": round(run / len(tr), 4), "dev_sentiment_f1": rs["macro_f1"],
                        "dev_emotion_f1": re_["macro_f1"], "dev_score": round(score, 4)})
        print(f"[mood] epoch {ep + 1}/{a.epochs} loss {run / len(tr):.4f} dev sentiment F1 {rs['macro_f1']:.3f} "
              f"emotion F1 {re_['macro_f1']:.3f} score {score:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if score > best:
            best = score
            torch.save(head.state_dict(), folder / "mood.pt")
    n_params = sum(p.numel() for p in head.parameters())
    mcfg = {"arch": arch, "sentiments": list(SENTIMENTS), "emotions": list(EMOTIONS), "task": "ml", "params": n_params,
            "encoder": a.tag, "encoder_frozen": True, "augment": a.aug, "pairs": a.pairs, "epochs": a.epochs, "lr": a.lr, "batch": a.batch, "seed": a.seed,
            "train_rows": len(tr), "dev_rows": len(dv), "best_dev_mean_f1": round(best, 4),
            "minutes": round((time.time() - t0) / 60, 2), "history": history}
    (folder / "mood_config.json").write_text(json.dumps(mcfg, indent=2), encoding="utf-8")
    print("DONE", {k: v for k, v in mcfg.items() if k != "history"})


@torch.no_grad()
def evaluate(tiny, head, vocab, cfg, rows, dev, batch=128):
    head.eval()
    ps, pe = [], []
    for k in range(0, len(rows), batch):
        s, e = head_logits(tiny, head, vocab, cfg, [r["x"] for r in rows[k:k + batch]], dev)
        ps += s.argmax(-1).tolist()
        pe += e.argmax(-1).tolist()
    head.train()
    return (f1_report([r["s"] for r in rows], ps, SENTIMENTS), f1_report([r["e"] for r in rows], pe, EMOTIONS))


def ngrams(text, n=(1, 2, 3, 4)):
    t = f" {text} "
    return [t[i:i + k] for k in n for i in range(len(t) - k + 1)]


def baseline(tr, te, key, n_cls, dev, epochs=30, max_feats=20000):
    """Character 1-4-gram bag of words + logistic regression (class-weighted), trained with AdamW."""
    vocab = {g: i for i, (g, _) in enumerate(Counter(g for r in tr for g in set(ngrams(r["x"]))).most_common(max_feats))}

    def featurise(rows):
        x = torch.zeros(len(rows), len(vocab))
        for i, r in enumerate(rows):
            for g in ngrams(r["x"]):
                if g in vocab:
                    x[i, vocab[g]] = 1.0
        return x
    rows = [r for r in tr if r[key] != IGNORE]
    x, y = featurise(rows).to(dev), torch.tensor([r[key] for r in rows], device=dev)
    lin = nn.Linear(len(vocab), n_cls).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=2e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss(weight=class_weights(y.tolist(), n_cls).to(dev))
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        for b in torch.randperm(len(rows), generator=g).split(256):
            b = b.to(dev)
            loss = crit(lin(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return lin(featurise(te).to(dev)).argmax(-1).tolist()


TEST_SETS = (("comments", "mood", "DravidianCodeMix test: Manglish YouTube comments; human sentiment, silver emotion "
                                  "(GoEmotions on our machine translation)"),
             ("everyday", "mood_pairs", "everyday sentences held out from the Manglish-English pairs; silver labels "
                                        "(GoEmotions on the human English)"))


def run_eval(a):
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = Mood(a.tag, device=dev)
    mcfg = json.loads((OUT_DIR / a.tag / "mood_config.json").read_text(encoding="utf-8"))
    tr = read_rows("train") + (read_rows("train", "mood_pairs") if mcfg.get("pairs") else [])
    major = {k: Counter(r[k] for r in tr if r[k] != IGNORE).most_common(1)[0][0] for k in ("s", "e")}
    res = {"encoder": a.tag, "trained_on_everyday": bool(mcfg.get("pairs")), "train_rows": len(tr), "sets": {}}
    for name, stem, about in TEST_SETS:
        if not (PROC_DIR / f"{stem}_test.jsonl").exists():
            continue
        te = read_rows("test", stem)
        gs, ge = [r["s"] for r in te], [r["e"] for r in te]
        rs, re_ = evaluate(m.tiny, m.head, m.vocab, m.cfg, te, dev)
        res["sets"][name] = {
            "about": about, "rows": len(te), "ours": {"sentiment": rs, "emotion": re_},
            "char_ngram_logreg": {"sentiment": f1_report(gs, baseline(tr, te, "s", len(SENTIMENTS), dev), SENTIMENTS),
                                  "emotion": f1_report(ge, baseline(tr, te, "e", len(EMOTIONS), dev), EMOTIONS)},
            "majority": {"sentiment": f1_report(gs, [major["s"]] * len(te), SENTIMENTS),
                         "emotion": f1_report(ge, [major["e"]] * len(te), EMOTIONS)}}
    if a.hand:  # a hand-labelled CSV: text,sentiment,emotion
        import csv
        rows = [r for r in csv.DictReader(open(a.hand, encoding="utf-8")) if r.get("sentiment") or r.get("emotion")]
        preds = m.predict([r["text"] for r in rows])
        gold_s = [SENTIMENTS.index(r["sentiment"].strip().lower()) if r.get("sentiment") else IGNORE for r in rows]
        gold_e = [EMOTIONS.index(r["emotion"].strip().lower()) if r.get("emotion") else IGNORE for r in rows]
        res["hand_labelled"] = {"file": str(a.hand),
                                "sentiment": f1_report(gold_s, [SENTIMENTS.index(p["sentiment"]) for p in preds], SENTIMENTS),
                                "emotion": f1_report(gold_e, [EMOTIONS.index(p["emotion"]) for p in preds], EMOTIONS)}
    out = RES_DIR / "ours_mood"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mood.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "mood.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    return res


def markdown(res):
    systems = [("Manglish-Tiny mood head", "ours"), ("char n-gram logistic regression", "char_ngram_logreg"),
               ("majority class", "majority")]
    lines = ["# Mood head on Manglish-Tiny", "",
             f"Trained on {res['train_rows']:,} rows (DravidianCodeMix comments"
             + (" + everyday sentences" if res["trained_on_everyday"] else "") + "); the baseline sees the same rows."]
    for name, v in res["sets"].items():
        lines += ["", f"## {name.capitalize()} ({v['rows']:,} sentences)", "", v["about"] + ".", "",
                  "| system | sentiment acc | sentiment macro-F1 | emotion acc | emotion macro-F1 |", "|---|---|---|---|---|"]
        for label, k in systems:
            s, e = v[k]["sentiment"], v[k]["emotion"]
            lines.append(f"| {label} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {e['accuracy']:.3f} | {e['macro_f1']:.3f} |")
        for title, key, labels in (("Sentiment", "sentiment", SENTIMENTS), ("Emotion", "emotion", EMOTIONS)):
            per = v["ours"][key]["per_class"]
            lines += ["", f"{title} F1 per class (ours): " + ", ".join(
                f"{c} {per[c]['f1']:.2f} ({per[c]['support']})" for c in labels if per[c]["support"])]
    if "hand_labelled" in res:
        h = res["hand_labelled"]
        lines += ["", f"## Hand-labelled sentences ({h['sentiment']['n']} sentiment, {h['emotion']['n']} emotion)", "",
                  f"sentiment accuracy {h['sentiment']['accuracy']:.3f}, macro-F1 {h['sentiment']['macro_f1']:.3f}; "
                  f"emotion accuracy {h['emotion']['accuracy']:.3f}, macro-F1 {h['emotion']['macro_f1']:.3f}"]
    return "\n".join(lines) + "\n"


def export(a):
    """mood.onnx (+ int8) next to the Tiny export in <tag>/onnx: encoder memory of one sentence -> probabilities.
    The browser runs the encoder it already has on the sentence (ml task token), then this."""
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    m = Mood(a.tag, device="cpu")
    out = OUT_DIR / a.tag / "onnx"
    mem, _ = encode(m.tiny, m.vocab, m.cfg, ["njan nale varum"], "cpu")
    torch.onnx.export(MoodOnnx(m.head).eval(), (mem,), out / "mood.onnx", input_names=["memory"],
                      output_names=["sentiment", "emotion"], dynamic_axes={"memory": {1: "s"}}, opset_version=17,
                      do_constant_folding=True, dynamo=False)
    quantize_dynamic(out / "mood.onnx", out / "mood.int8.onnx", weight_type=QuantType.QInt8)
    mcfg = json.loads((OUT_DIR / a.tag / "mood_config.json").read_text(encoding="utf-8"))
    (out / "mood_config.json").write_text(json.dumps({k: mcfg[k] for k in ("sentiments", "emotions", "task")}, indent=2),
                                          encoding="utf-8")
    texts = ["enikku ishtayi", "valare mosham padam", "nee evide aan pokunne?", "chunk ❤️ love you", "kidu trailer!!!"]
    rows = []
    for suffix in ("", ".int8"):
        sess = ort.InferenceSession(str(out / f"mood{suffix}.onnx"))
        for t, ref in zip(texts, m.predict(texts)):
            mem, _ = encode(m.tiny, m.vocab, m.cfg, [prep(t)], "cpu")
            s, e = sess.run(None, {"memory": mem.numpy()})
            rows.append({"onnx": f"mood{suffix}", "text": t, "same": SENTIMENTS[int(np.argmax(s))] == ref["sentiment"]
                         and EMOTIONS[int(np.argmax(e))] == ref["emotion"]})
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(out.glob("mood*.onnx"))}
    report = {"sizes_mb": sizes, "parity": rows}
    (out / "mood_export_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not all(r["same"] for r in rows if r["onnx"] == "mood"):
        sys.exit("fp32 mood.onnx disagrees with PyTorch; do not ship this export.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "predict", "export"])
    ap.add_argument("text", nargs="*")
    ap.add_argument("--tag", default=TINY_TAG)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--aug", action="store_true", help="train on dialect / phonetic / noisy copies too")
    ap.add_argument("--pairs", action="store_true", help="also train on the everyday sentences (mood_data.py --pairs)")
    ap.add_argument("--hand", help="hand-labelled CSV (text,sentiment,emotion) to score as well")
    ap.add_argument("--device", choices=["cuda", "cpu"])
    a = ap.parse_args(argv)
    if a.cmd == "train":
        return train(a)
    if a.cmd == "eval":
        return run_eval(a)
    if a.cmd == "export":
        return export(a)
    sys.stdout.reconfigure(encoding="utf-8")
    for t, p in zip(a.text, Mood(a.tag, device=a.device).predict(a.text)):
        print(f"{t}\t{p['sentiment']} ({p['sentiment_scores'][p['sentiment']]:.2f})\t"
              f"{p['emotion']} ({p['emotion_scores'][p['emotion']]:.2f})")


if __name__ == "__main__":
    main()
