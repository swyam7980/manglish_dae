"""Score Google / Azure translation on the same IN22 inputs as the local translators (eval_translators.py) and merge
them into results/ours_en/translators.{json,md}.

The inputs are the real Malayalam and the Malayalam script our current Tiny wrote from the Manglish, both already saved
in preds_mt_<set>.csv, so only the online call is new. Default inputs fit Google's free 500k characters a month:

    python src/eval_online.py --services google azure --dry-run      # characters each service would be sent
    python src/eval_online.py --services azure --inputs gold tiny_dialect_typed tiny_dialect_noisy tiny_dialect_dialect
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import RES_DIR

SETS = ("in22_conv", "in22_gen")
BEST = "it2_1b"
LOCAL = ("sarvam",)  # local models scored the same way (sarvam_mt.py); loaded before anything imports deps_mt

COLUMNS = {"gold": "ml", "tiny_dialect_typed": "script_ours_tiny_dialect__typed",
           "tiny_dialect_noisy": "script_ours_tiny_dialect__noisy", "tiny_dialect_mixed": "script_ours_tiny_dialect__mixed",
           "tiny_dialect_dialect": "script_ours_tiny_dialect__dialect"}
DEFAULT_INPUTS = {"in22_conv": ("gold", "tiny_dialect_typed"), "in22_gen": ("gold",)}


def main(argv=None):
    from eval_en import boot, en_scores, sentence_chrf
    ap = argparse.ArgumentParser()
    ap.add_argument("--services", nargs="+", choices=["google", "azure", *LOCAL], required=True)
    ap.add_argument("--inputs", nargs="+", choices=list(COLUMNS), help="same inputs for both sets (default: "
                    "conversation real + Tiny typed, general real only: fits Google's free tier)")
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--max-month-chars", type=int, help="allow this many characters this month (default: free tier)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out = RES_DIR / "ours_en"
    path = out / "translators.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    frames = {s: pd.read_csv(out / f"preds_mt_{s}.csv") for s in a.sets}
    plan = {s: tuple(a.inputs) if a.inputs else DEFAULT_INPUTS[s] for s in a.sets}
    for service in a.services:
        if service in LOCAL:
            if a.dry_run:
                continue
            from sarvam_mt import SarvamTranslator
            tr = SarvamTranslator()
        else:
            from online_mt import OnlineTranslator
            tr = OnlineTranslator(service, a.max_month_chars)
            texts = [t for s, keys in plan.items() for k in keys for t in frames[s][COLUMNS[k]].fillna("").astype(str)]
            print(f"[{service}] {tr.cost_of(texts):,} new characters; used this month {tr.used():,} of {tr.limit:,}")
            if a.dry_run:
                continue
        for st, keys in plan.items():
            f, refs = frames[st], frames[st]["en"].astype(str).tolist()
            for k in keys:
                p = tr.translate(f[COLUMNS[k]].fillna("").astype(str).tolist())
                f[f"{service}__{k}"] = p
                summary.setdefault(st, {}).setdefault(service, {})[k] = en_scores(p, refs)
                print(f"[{service}] {st}/{k}: {summary[st][service][k]}", flush=True)
            f.to_csv(out / f"preds_mt_{st}.csv", index=False)
            path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        del tr
    if a.dry_run:
        return
    rng = np.random.default_rng(0)
    vs = [v for v in summary.get("vs", []) if v["a"] not in a.services]
    for st, f in frames.items():
        refs = f["en"].astype(str).tolist()
        for service in a.services:
            for k in plan[st]:
                ours = f"{BEST}__{k}"
                if ours in f and f"{service}__{k}" in f:
                    m, lo, hi = boot(sentence_chrf(f[f"{service}__{k}"].astype(str).tolist(), refs),
                                     sentence_chrf(f[ours].fillna("").astype(str).tolist(), refs), rng)
                    vs.append({"set": st, "input": k, "a": service, "b": BEST, "mean": m, "lo": lo, "hi": hi})
    summary["vs"] = vs
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    from eval_translators import write_markdown  # imports deps_mt: only after the local models are done
    write_markdown(summary, out / "translators.md")
    print((out / "translators.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
