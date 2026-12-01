"""Malayalam-script -> English translators for the two-model pipeline (Manglish -> script -> English).

IndicTrans2's custom code needs transformers 4.x while the project runs 5.x, so run anything here with an isolated
folder first on the path:  pip install --target .deps_mt transformers==4.46.3 tokenizers==0.20.3 huggingface_hub==0.26.2
sacremoses indic-nlp-library-itt requests regex joblib click  ; set PYTHONPATH=.deps_mt
IndicProcessor below ports the steps of IndicTransToolkit 1.1.1 (a Cython package) that Malayalam-to-English uses.
"""
import json
import struct
import unicodedata
from pathlib import Path

import torch

from config import OUT_DIR
from memory import run_with_backoff

SYSTEMS = {"it2_dist": ("indictrans", "ai4bharat/indictrans2-indic-en-dist-200M"),
           "it2_1b": ("indictrans", "ai4bharat/indictrans2-indic-en-1B"),
           "opus": ("marian", "Helsinki-NLP/opus-mt-ml-en"),
           "madlad": ("madlad", "google/madlad400-3b-mt"),
           "nllb": ("nllb", "facebook/nllb-200-distilled-600M"),
           "it2_1b_lora": ("indictrans", "ai4bharat/indictrans2-indic-en-1B"),
           "it2_1b_lora2": ("indictrans", "ai4bharat/indictrans2-indic-en-1B"),
           "it2_1b_lora3": ("indictrans", "ai4bharat/indictrans2-indic-en-1B"),
           "it2_1b_lora4": ("indictrans", "ai4bharat/indictrans2-indic-en-1B")}  # lora_mt.py: outputs/it2_1b_lora_fp16
LICENCES = {"it2_dist": "MIT", "it2_1b": "MIT", "opus": "Apache-2.0", "madlad": "Apache-2.0", "nllb": "CC BY-NC 4.0", "it2_1b_lora": "MIT (our fine-tune)", "it2_1b_lora2": "MIT (our fine-tune)", "it2_1b_lora3": "MIT (our fine-tune)", "it2_1b_lora4": "MIT (our fine-tune)"}
BEST = "it2_1b"  # highest scores on IN22 among the redistributable translators (results/ours_en/translators.md)
FINE_TUNED = ("it2_1b_lora4", "it2_1b_lora3")  # BEST fine-tuned to read our script model's Malayalam, first one found is used (lora_mt.py, README)


def default_translator():
    """The translator the app and pipeline use: our fine-tune when its folder is on this PC (run 4, which also saw
    film dialogue, else run 3), else BEST. Evaluations keep comparing against BEST."""
    return next((n for n in FINE_TUNED if (OUT_DIR / f"{n}_fp16" / "model.safetensors").exists()), BEST)


DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}


def read_safetensors(path):
    """{name: tensor} from a .safetensors file with plain reads. Windows maps the whole file when safetensors loads it,
    and with a small page file that ends in "paging file too small" or an access violation for a multi-GB model."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(base + start)
            yield name, torch.frombuffer(bytearray(f.read(end - start)),
                                         dtype=DTYPES[meta["dtype"]]).reshape(meta["shape"])


class IndicProcessor:
    """Punctuation and numeral normalisation, placeholders for numbers and URLs, Indic tokenising, and transliteration
    of the Malayalam to Devanagari, which is the form IndicTrans2 was trained on."""

    def __init__(self):
        import regex as re
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
        from indicnlp.tokenize import indic_tokenize
        from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
        from sacremoses import MosesDetokenizer
        self.re, self.tok, self.xl = re, indic_tokenize, UnicodeIndicTransliterator()
        self.norm = IndicNormalizerFactory().get_normalizer("ml")
        self.detok = MosesDetokenizer(lang="en")
        self.punc = [(r"\r", ""), (r"\(\s*", "("), (r"\s*\)", ")"), (r"\s:\s?", ":"), (r"\s;\s?", ";"),
                     (r"[`´‘‚’]", "'"), (r"[„“”«»]", '"'), (r"[–—]", "-"), (r" %", "%"),
                     (r" ([?!;])", r"\1"), (r"[ ]{2,}", " "), (r"\) ([\.!:?;,])", r")\1"), (r"(\d) %", r"\1%"),
                     (r"\"([,\.]+)", r'\1"'), (r"(\d) (\d)", r"\1.\2")]
        self.patterns = [("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}"),
                         ("url", r"\b(?<![\w/.])(?:(?:https?|ftp)://)?(?:(?:[\w-]+\.)+(?!\.))(?:[\w/\-?#&=%.]+)+(?!\.\w+)\b"),
                         ("num", r"(~?\d+\.?\d*\s?%?\s?-?\s?~?\d+\.?\d*\s?%|~?\d+%|\d+[-\/.,:']\d+[-\/.,:'+]\d+(?:\.\d+)?"
                                 r"|\d+[-\/.:'+]\d+(?:\.\d+)?)"),
                         ("other", r"[A-Za-z0-9]*[#|@]\w+")]

    def _placeholders(self, text):
        found, n = {}, 1
        for kind, pat in self.patterns:
            for m in sorted(set(self.re.findall(pat, text))):
                if (kind == "url" and len(m.replace(".", "")) < 4) or (
                        kind == "num" and len(m.replace(" ", "").replace(".", "").replace(":", "")) < 4):
                    continue
                for form in (f"<ID{n}>", f"< ID{n} >", f"[ID{n}]", f"[ ID{n} ]", f"[ID {n}]", f"<ID{n}]", f"< ID{n}]",
                             f"<ID{n} ]", f"<id{n}>", f"< id{n} >", f"[id{n}]", f"[ id{n} ]", f"[id {n}]", f"<id{n}]",
                             f"< id{n}]", f"<id{n} ]"):
                    found[form] = m
                text = text.replace(m, f"<ID{n}>")
                n += 1
        return self.re.sub(r"\s+", " ", text).replace(">/", ">").replace("]/", "]"), found

    def pre(self, sent):
        for pat, rep in self.punc:
            sent = self.re.sub(pat, rep, sent)
        sent = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in sent.strip())
        sent, found = self._placeholders(sent)
        joined = " ".join(self.tok.trivial_tokenize(self.norm.normalize(sent.strip()), "ml"))
        xlated = self.xl.transliterate(joined, "ml", "hi").replace(" ् ", "्").strip()
        return f"mal_Mlym eng_Latn {xlated}", found

    def post(self, sent, found):
        for k, v in found.items():
            sent = sent.replace(k, v)
        return self.detok.detokenize(sent.split(" "))


class Translator:
    def __init__(self, name=BEST, device=None, beams=5, max_len=256, path=None):
        self.name, (self.kind, repo) = name, SYSTEMS[name]
        fp16 = OUT_DIR / f"{name}_fp16"  # convert_translator.py: half the memory to load
        repo = path or (fp16 if (fp16 / "model.safetensors").exists() else repo)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.beams, self.max_len = beams, max_len
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        remote = self.kind == "indictrans"
        extra = {"src_lang": "mal_Mlym"} if self.kind == "nllb" else {}
        self.tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=remote, **extra)
        kw = {"attn_implementation": "eager"} if remote else {}
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        weights = Path(repo) / "model.safetensors"
        if weights.exists():
            self.model = self._load_local(repo, weights, dtype, remote, kw)
        else:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(repo, trust_remote_code=remote, torch_dtype=dtype,
                                                               low_cpu_mem_usage=True, **kw)
        self.model = self.model.to(self.device).eval()
        self.proc = IndicProcessor() if remote else None

    @staticmethod
    def _load_local(repo, weights, dtype, remote, kw):
        """Build the model, then copy the weights in one tensor at a time with plain file reads. Loading a multi-GB
        file the usual way maps it whole into memory (and transformers 4.x copies a passed state dict), which crashes
        on a PC with a small page file."""
        from transformers import AutoConfig, AutoModelForSeq2SeqLM
        config = AutoConfig.from_pretrained(repo, trust_remote_code=remote)
        model = AutoModelForSeq2SeqLM.from_config(config, trust_remote_code=remote, torch_dtype=dtype, **kw)
        params = model.state_dict()
        loaded = set()
        with torch.no_grad():
            for k, v in read_safetensors(weights):
                if k in params:
                    params[k].copy_(v)
                    loaded.add(k)
        missing = [k for k in params if k not in loaded and not k.endswith(("lm_head.weight", "embed_positions.weights"))]
        if missing:
            raise RuntimeError(f"{len(missing)} weights missing from {weights}, e.g. {missing[:3]}")
        return model

    def _gen_kwargs(self):
        kw = {"num_beams": self.beams, "max_length": self.max_len, "do_sample": False}
        if self.kind == "indictrans":
            kw.update(use_cache=True, min_length=0, num_return_sequences=1)
        if self.kind == "nllb":
            kw["forced_bos_token_id"] = self.tok.convert_tokens_to_ids("eng_Latn")
        return kw

    def _chunk(self, chunk):
        if self.kind == "indictrans":
            pairs = [self.proc.pre(s) for s in chunk]
            text = [p[0] for p in pairs]
        else:
            text = [f"<2en> {s}" for s in chunk] if self.kind == "madlad" else list(chunk)
        x = self.tok(text, truncation=True, padding="longest", max_length=self.max_len, return_tensors="pt",
                     return_attention_mask=True).to(self.device)
        with torch.no_grad():
            y = self.model.generate(**x, **self._gen_kwargs())
        if self.kind == "indictrans":
            with self.tok.as_target_tokenizer():
                out = self.tok.batch_decode(y.detach().cpu().tolist(), skip_special_tokens=True,
                                            clean_up_tokenization_spaces=True)
            return [self.proc.post(s, p[1]).strip() for s, p in zip(out, pairs)]
        return [s.strip() for s in self.tok.batch_decode(y, skip_special_tokens=True)]

    def translate(self, texts, batch=16):
        texts = [str(t) if str(t).strip() else "." for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths batch together: less padding
        done = run_with_backoff(self._chunk, [texts[i] for i in order], batch)[0]
        out = [""] * len(texts)
        for i, s in zip(order, done):
            out[i] = s
        return out
