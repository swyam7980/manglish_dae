"""Fine-tune IndicTrans2 1B (Malayalam -> English) with LoRA on conversational pairs and on our script model's output.

The translator has only seen well-formed Malayalam, but in our pipeline it reads what Manglish-Tiny wrote, mistakes
and all, and IndicTrans2 is weakest on conversation. The training rows (`data`):

  * film dialogue: OpenSubtitles pairs (subs_data.py) whose English matches the Malayalam (LaBSE >= LABSE_MIN),
    each once from the real Malayalam and once from the script our Tiny writes for its Manglish;
  * replay: REPLAY pairs of the BPCC / PMIndia / Wikimedia set (en_data.py) the same two ways, so formal text is
    not forgotten.

LoRA (Hu et al., 2022) adds rank-R updates to every attention projection and feed-forward layer; the 1B base weights
stay frozen in bf16, so training fits a 6 GB GPU with gradient checkpointing. peft needs a newer transformers than
IndicTrans2's code runs on, so the adapter is written out here. `merge` folds it into a new 16-bit copy,
outputs/it2_1b_lora_fp16, which translators.Translator loads like the original (--translator-dir, or SYSTEMS "it2_lora").

    python src/lora_mt.py data             # -> data/processed/mt_ft_{train,dev}.jsonl
    python src/lora_mt.py train            # -> outputs/it2_1b_lora/{lora.pt, train_info.json}
    python src/lora_mt.py merge            # -> outputs/it2_1b_lora_fp16/
"""
import argparse
import json
import math
import random
import shutil
import time

import deps_mt  # noqa: F401  (must come before transformers)
import torch
from torch import nn

from config import OUT_DIR, PROC_DIR, SEED

LABSE_MIN = 0.75
REPLAY = 60000
DEV_ROWS = 1000
TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
R, ALPHA, DROPOUT = 16, 32, 0.05
LR, BATCH, ACCUM, EPOCHS, MAX_TOK = 2e-4, 8, 4, 1, 128
TAG = "it2_1b_lora"


# ------------------------------------------------------------------ data
def build_data(tiny_tag=None, seed=SEED, batch=256):
    """Rows {src, en, kind}: kind is subs_real, subs_script, replay_real or replay_script."""
    from en_data import render
    from extra_data import read_jsonl
    from translate import Translator as FirstStage
    rng = random.Random(f"{seed}-mtft")
    subs = [r for r in read_jsonl(PROC_DIR / "ours_subs_train.jsonl") if r.get("labse", 0) >= LABSE_MIN]
    replay = rng.sample(read_jsonl(PROC_DIR / "ours_en_train.jsonl"), REPLAY)
    pairs = [("subs", r) for r in subs] + [("replay", r) for r in replay]
    manglish = [render(r["toks"], rng) for _, r in pairs]
    first = FirstStage("tiny", OUT_DIR / tiny_tag if tiny_tag else None, guard=False)
    script = first.translate(manglish, "ml", batch)
    rows = []
    for (kind, r), s in zip(pairs, script):
        rows.append({"src": r["ml"], "en": r["en"], "kind": f"{kind}_real"})
        rows.append({"src": s, "en": r["en"], "kind": f"{kind}_script", "manglish": None})
    for row, m in zip(rows[1::2], manglish):
        row["manglish"] = m
    # hold out whole pairs: both versions of a dev pair stay out of training
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    dev_pairs = set(idx[:DEV_ROWS // 2])
    train, dev = [], []
    for i in range(len(pairs)):
        (dev if i in dev_pairs else train).extend(rows[2 * i: 2 * i + 2])
    rng.shuffle(train)
    for name, part in (("train", train), ("dev", dev)):
        with open(PROC_DIR / f"mt_ft_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"subs_pairs": len(subs), "replay_pairs": len(replay), "train_rows": len(train), "dev_rows": len(dev),
             "labse_min": LABSE_MIN, "first_stage": tiny_tag or "default"}
    (PROC_DIR / "mt_ft.stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)
    return stats


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B(A(dropout(x))); W frozen, A and B trained (B starts at zero, so y starts as W x)."""

    def __init__(self, base, r=R, alpha=ALPHA, dropout=DROPOUT):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.a = nn.Linear(base.in_features, r, bias=False)
        self.b = nn.Linear(r, base.out_features, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.a.to(base.weight.device, torch.float32)
        self.b.to(base.weight.device, torch.float32)

    def forward(self, x):
        y = self.base(x)
        return y + (self.b(self.a(self.drop(x).to(torch.float32))) * self.scale).to(y.dtype)

    def merged_weight(self):
        return (self.base.weight.float() + self.scale * self.b.weight @ self.a.weight).to(self.base.weight.dtype)


def add_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in TARGETS and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child))
                names.append(f"{name}.{child_name}" if name else child_name)
    return names


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".a.weight" in k or ".b.weight" in k}


def load_translator(device="cuda"):
    from translators import Translator
    tr = Translator("it2_1b", device=device, beams=5)
    tr.model.to(torch.bfloat16)
    return tr


_MOSES = []


def moses(text):
    """English as IndicTrans2 saw it in training: Moses-tokenised, punctuation split off ("parks : Epcot , and").
    Its target vocabulary has no attached punctuation, so raw English turns every comma into <unk> and a model tuned on
    it learns to drop them (Translator.translate Moses-detokenises the output again)."""
    if not _MOSES:
        from sacremoses import MosesTokenizer
        _MOSES.append(MosesTokenizer(lang="en"))
    return _MOSES[0].tokenize(text, return_str=True, escape=False)


def encode(tr, rows):
    """Tokenised batch: sources through IndicTrans2's own preprocessing, English targets as labels (-100 padding)."""
    src = [tr.proc.pre(r["src"])[0] for r in rows]
    x = tr.tok(src, truncation=True, padding="longest", max_length=MAX_TOK, return_tensors="pt")
    with tr.tok.as_target_tokenizer():
        y = tr.tok([moses(r["en"]) for r in rows], truncation=True, padding="longest", max_length=MAX_TOK,
                   return_tensors="pt")
    labels = y["input_ids"].masked_fill(y["attention_mask"] == 0, -100)
    return x["input_ids"], x["attention_mask"], labels


def usable(tr, r):
    """IndicTrans2 swaps long numbers and URLs for <ID> tags the English does not carry: leave those rows out."""
    return r["src"].strip() and r["en"].strip() and not tr.proc.pre(r["src"])[1]


@torch.no_grad()
def dev_loss(tr, rows, dev):
    tr.model.eval()
    tot, n = 0.0, 0
    for k in range(0, len(rows), 16):
        ids, mask, labels = encode(tr, rows[k:k + 16])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = tr.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=labels.to(dev))
        toks = int(labels.ne(-100).sum())
        tot += out.loss.item() * toks
        n += toks
    tr.model.train()
    return tot / max(1, n)


def train(a):
    from extra_data import read_jsonl
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = "cuda"
    tr = load_translator(dev)
    keep = lambda r: not a.kinds or r["kind"] in a.kinds
    train_rows = [r for r in read_jsonl(PROC_DIR / "mt_ft_train.jsonl") if keep(r) and usable(tr, r)]
    dev_rows = [r for r in read_jsonl(PROC_DIR / "mt_ft_dev.jsonl") if keep(r) and usable(tr, r)]
    if a.real_share is not None:  # keep only this share of the real-Malayalam rows
        real = [r for r in train_rows if r["kind"].endswith("_real")]
        other = [r for r in train_rows if not r["kind"].endswith("_real")]
        train_rows = other + real[: int(a.real_share * len(real))]
        rng.shuffle(train_rows)
    if a.max_train:
        train_rows = train_rows[: a.max_train]
    names = add_lora(tr.model)
    for m in (tr.model.model.encoder, tr.model.model.decoder):
        m.gradient_checkpointing = True
        # checkpointed layers only pass gradients back when their input needs one: make the embeddings' output do so
        m.embed_tokens.register_forward_hook(lambda mod, inp, out: out.requires_grad_(True))
    params = [p for p in tr.model.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in params)
    print(f"[lora] {len(names)} layers, {n_lora / 1e6:.1f}M trainable parameters, {len(train_rows)} rows", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(train_rows) / (a.batch * a.accum))
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    out = OUT_DIR / a.tag
    out.mkdir(parents=True, exist_ok=True)
    base_dev = dev_loss(tr, dev_rows, dev)
    print(f"[lora] dev loss before {base_dev:.4f}", flush=True)
    tr.model.train()
    history, best, step, t0 = [{"step": 0, "dev_loss": round(base_dev, 4)}], base_dev, 0, time.time()
    for ep in range(a.epochs):
        # batches of similar length, in random order
        idx = sorted(range(len(train_rows)), key=lambda i: (len(train_rows[i]["src"]), rng.random()))
        batches = [idx[k:k + a.batch] for k in range(0, len(idx), a.batch)]
        rng.shuffle(batches)
        run = 0.0
        for bi, b in enumerate(batches):
            ids, mask, labels = encode(tr, [train_rows[i] for i in b])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = tr.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=labels.to(dev)).loss
            (loss / a.accum).backward()
            run += loss.item()
            if (bi + 1) % a.accum == 0 or bi == len(batches) - 1:
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % a.eval_every == 0 or bi == len(batches) - 1:
                    d = dev_loss(tr, dev_rows, dev)
                    history.append({"step": step, "train_loss": round(run / (a.accum * a.eval_every), 4),
                                    "dev_loss": round(d, 4)})
                    print(f"[lora] step {step}/{steps} train {run / (a.accum * a.eval_every):.4f} dev {d:.4f} "
                          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
                    run = 0.0
                    if d < best:
                        best = d
                        torch.save(lora_state(tr.model), out / "lora.pt")
    info = {"base": "ai4bharat/indictrans2-indic-en-1B", "kinds": a.kinds, "real_share": a.real_share, "targets": TARGETS, "r": R, "alpha": ALPHA, "dropout": DROPOUT,
            "lr": a.lr, "batch": a.batch, "accum": a.accum, "epochs": a.epochs, "steps": step, "train_rows": len(train_rows),
            "dev_rows": len(dev_rows), "trainable_params": n_lora, "dev_loss_before": round(base_dev, 4),
            "best_dev_loss": round(best, 4), "minutes": round((time.time() - t0) / 60, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "history": history}
    (out / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("DONE", {k: v for k, v in info.items() if k != "history"})


def merge(a):
    """outputs/it2_1b_lora_fp16: the base fp16 copy with W + (alpha / r) B A written into each adapted layer."""
    from safetensors.torch import save_file
    from translators import read_safetensors
    src = OUT_DIR / "it2_1b_fp16"
    lora = torch.load(OUT_DIR / a.tag / "lora.pt", map_location="cpu")
    out = OUT_DIR / f"{a.tag}_fp16"
    out.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "model.safetensors":
            shutil.copy(p, out / p.name)
    merged, n = {}, 0
    scale = ALPHA / R
    for k, v in read_safetensors(src / "model.safetensors"):
        stem = k[: -len(".weight")] if k.endswith(".weight") else None
        if stem and f"{stem}.a.weight" in lora:
            delta = scale * lora[f"{stem}.b.weight"].float() @ lora[f"{stem}.a.weight"].float()
            v = (v.float() + delta).to(v.dtype)
            n += 1
        merged[k] = v.contiguous()
    save_file(merged, str(out / "model.safetensors"), metadata={"format": "pt"})
    print(f"merged {n} layers into {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "merge"])
    ap.add_argument("--tiny", help="first-stage Tiny tag for the script versions (default: the app's default)")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--accum", type=int, default=ACCUM)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default=TAG, help="output folder; merge writes <tag>_fp16 (register it in translators.SYSTEMS)")
    ap.add_argument("--kinds", nargs="+", help="train only on these row kinds, e.g. replay_script replay_real")
    ap.add_argument("--real-share", type=float, help="keep this share of the *_real rows")
    a = ap.parse_args(argv)
    if a.cmd == "data":
        return build_data(a.tiny)
    if a.cmd == "train":
        return train(a)
    return merge(a)


if __name__ == "__main__":
    main()
