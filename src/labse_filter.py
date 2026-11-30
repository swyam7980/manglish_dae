"""Score how well each subtitle pair's English matches its Malayalam with LaBSE (Feng et al., 2022;
sentence-transformers/LaBSE, Apache-2.0): the cosine of the two sentence embeddings, the usual filter for mined or
drifting parallel text. Adds "labse" to every row of data/processed/ours_subs_train.jsonl (rewritten in place).

    python src/labse_filter.py [--device cpu]

The embedding is the sentence-transformers recipe written out: BERT's [CLS] vector, a 768x768 tanh layer (2_Dense),
then unit length.
"""
import argparse
import json

import torch

from config import PROC_DIR

MODEL = "sentence-transformers/LaBSE"


class LaBSE:
    def __init__(self, device="cpu"):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer
        path = snapshot_download(MODEL, allow_patterns=["config.json", "model.safetensors", "tokenizer*", "vocab.txt",
                                                        "special_tokens_map.json", "2_Dense/*"])
        self.dev = device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.bert = AutoModel.from_pretrained(path).to(device).eval()
        w = load_file(f"{path}/2_Dense/model.safetensors")
        self.dense = torch.nn.Linear(768, 768).to(device)
        self.dense.load_state_dict({"weight": w["linear.weight"], "bias": w["linear.bias"]})

    @torch.no_grad()
    def embed(self, texts, batch=128):
        out = []
        for k in range(0, len(texts), batch):
            x = self.tok(texts[k:k + batch], return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.dev)
            cls = self.bert(**x).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(torch.tanh(self.dense(cls)), dim=-1).cpu())
        return torch.cat(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--file", default="ours_subs_train.jsonl")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    path = PROC_DIR / a.file
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    m = LaBSE(a.device)
    sims = []
    for k in range(0, len(rows), 4096):
        part = rows[k:k + 4096]
        sims += (m.embed([r["ml"] for r in part]) * m.embed([r["en"] for r in part])).sum(-1).tolist()
        print(f"{min(k + 4096, len(rows))}/{len(rows)}", flush=True)
    for r, s in zip(rows, sims):
        r["labse"] = round(s, 4)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    qs = sorted(sims)
    print({q: round(qs[int(q * (len(qs) - 1))], 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)})


if __name__ == "__main__":
    main()
