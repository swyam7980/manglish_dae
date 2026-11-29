"""Sarvam-Translate (sarvamai/sarvam-translate, GPL-3.0): Gemma 3 4B fine-tuned by Sarvam AI to translate between
English and 22 Indian languages, as a candidate second stage next to IndicTrans2.

Gemma 3 needs the project's own transformers (5.x), not the older copy in .deps_mt that IndicTrans2's code needs, so
import this module before anything imports deps_mt. The model is loaded in 4-bit (bitsandbytes NF4, about 3 GB), which
fits a 6 GB laptop GPU; decoding is greedy, as the model card shows.

    python src/sarvam_mt.py "ഞാൻ നാളെ വരും" "നീ എന്താ കഴിച്ചേ"
"""
import sys

import torch

MODEL = "sarvamai/sarvam-translate"
LICENCE = "GPL-3.0"


class SarvamTranslator:
    def __init__(self, device=None, max_new=256, four_bit=True):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new = max_new
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.tok.padding_side = "left"
        kw = {"dtype": torch.bfloat16}
        if four_bit and self.dev == "cuda":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
            kw["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, **kw).eval()
        if "device_map" not in kw:
            self.model.to(self.dev)

    def _prompt(self, text):
        msgs = [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def _chunk(self, chunk):
        x = self.tok([self._prompt(t) for t in chunk], return_tensors="pt", padding=True).to(self.model.device)
        y = self.model.generate(**x, max_new_tokens=self.max_new, do_sample=False)
        return [s.strip() for s in self.tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]

    def translate(self, texts, batch=8):
        """English for each Malayalam line, in input order (sorted by length inside, like translators.Translator)."""
        from memory import run_with_backoff
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] if texts[i].strip() else "." for i in order]
        preds, _ = run_with_backoff(self._chunk, sorted_texts, batch)
        out = [""] * len(texts)
        for i, p in zip(order, preds):
            out[i] = p
        return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for t, e in zip(sys.argv[1:], SarvamTranslator().translate(sys.argv[1:])):
        print(f"{t}\t{e}")
