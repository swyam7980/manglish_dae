# Manglish denoising adaptation: mBART-50 vs mT5 vs ByT5

Compares three pretrained multilingual encoder-decoder models on reconstructing clean Manglish (Malayalam in
Latin script) from synthetically corrupted Manglish, using LoRA with an identical budget for each model.
Claim is about denoising only; there is no translation claim. Methodology follows
`Manglish_DAE_Comparison_Research_Proposal.docx`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA build first (Windows/NVIDIA)
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Put the SeLLaI file in `data/raw/` (see `data/README.md`).

## Run, phase by phase (inside `src/`)

| Phase | Command | What to check |
|---|---|---|
| B data | `python data_prep.py` | class counts, filter funnel, train/val sizes, sample pairs |
| C baseline | `python evaluate.py --baseline` | CER clearly above 0 and in line with the noise rates |
| D lengths | `python check_lengths.py --size base` | essentially 0% over 128 for every tokenizer |
| E smoke | `python smoke_test.py --size base` | trainable < 5%, loss falls, non-empty output, peak GPU memory |
| F train | `python train.py --model mbart` then `mt5`, `byt5` (`--size small\|base`, `--grad-ckpt` if VRAM is tight) | loss falls smoothly, never NaN |
| G eval | `python evaluate.py --model mbart` (same for the others) | every model beats the baseline on CER and WER |
| H report | `python compare.py` and `python analyze.py` | `results/summary.{csv,md}`, `comparison.png`, `analysis_*.md` |

If a smoke test looks wrong (loss flat or huge, garbage output), run `python diagnose.py --model mt5` (or `mbart`, `byt5`).
It prints the plain pretrained model's loss on noisy -> clean pairs in the configured precision and in fp32, with a few
generations. `set MDAE_FORCE_FP32=1` (Windows; `export` elsewhere) forces fp32 for training and evaluation. Any run that
uses it is a precision deviation to report.

Or everything in order: `python run_all.py --size base [--smoke]`.

## Settings (all in `src/config.py`, shared by every model)

90/10 split, seed 42; max length 128 (sentences capped at 120 chars so ByT5's bytes are not truncated);
3 epochs, batch 2 x accumulation 8, LR 2e-4; LoRA r=16, alpha=32, dropout 0.05 on the attention projections;
greedy decoding. Noise: repetition p=0.10, duplication/deletion p=0.04, seeded per sentence (train and val use different seeds).

Choices the proposal does not fix, state these in the report:

- Noise probabilities 0.10 / 0.04, mBART uses `en_XX` for source and target, mT5 gets the prefix
  `reconstruct clean Manglish: `, sentences are lower-cased.
- **Precision deviation:** mBART trains in FP16 as proposed, but mT5 and ByT5 use bf16 (fp32 if the GPU has no bf16),
  because T5-family models overflow in fp16.
- mT5 and ByT5 must use the same size tier (`--size`).

## More data: three sources, one combined test set

Beyond the original Manglish class (2,934 train / 325 validation), `extra_data.py` builds a larger training file and a
combined multi-source test file from three sources:

| Source | Licence | Notes |
|---|---|---|
| SeLLaI Manglish class | CC BY 4.0 | original data, validation set unchanged |
| SeLLaI Mixed-Code class | CC BY 4.0 | Latin-script code-mixed captions, same file |
| Dakshina Malayalam romanised sentences | CC BY-SA 4.0 | `dakshina_dataset_v1.0.tar` from Google, about 2 GB; formal Wikipedia text; the loader reads only the Malayalam romanised files straight from the tar |

```bash
cd src
python extra_data.py --tag all --sellai-label Mixed-Code --dakshina ../data/raw/dakshina_dataset_v1.0.tar
```

This writes `data/processed/train_plus_all.jsonl` (18,548 sentences) and `test_all.jsonl` (2,059 sentences, 10% of each
extra source plus the original 325 validation sentences) and a `.stats.json` with the sanitiser's counts. No test
sentence is in any training file, and duplicates across sources (exact or ignoring spaces and punctuation) are removed.

**Sanitiser** (`sanitize.py`): repairs Unicode forms, HTML entities, control and zero-width characters, curly quotes,
emoji, URLs and mentions; drops non-Latin script, truncated fragments, elongated letters, digit- or symbol-heavy
lines, gibberish tokens, repeated words, single words and over-long lines (these are split at clause boundaries
first). Every dropped line is counted by reason, with examples, in the stats file. The original Manglish class is
audited but not re-filtered, so the 325-sentence validation set and all earlier results stay exactly comparable.

Train on it with `python train.py --model byt5 --train-file train_plus_all.jsonl --auto-batch --resume --tag-suffix _plusall`.

## Memory fail-safes

More data does not raise GPU memory (the batch does), but the tools protect a 6 GB card anyway; the effective batch
stays at 16 in every case:

- `--auto-batch` runs one forward and backward pass on the longest training examples and picks the largest micro-batch
  that fits the free VRAM with headroom (`memory.py`). The probe prints its predicted peaks; they matched real peaks.
- An out-of-memory error during training halves the micro-batch, rebuilds the model and retries (up to four times).
- `--resume` writes a checkpoint every 200 steps and continues from the latest one after a crash or power cut.
- Generation (`generation.py`) halves its batch on out-of-memory too.

## Extra seeds, deviations and the follow-up studies

- `train.py --seed N` changes only the training seed; the split and the validation noise stay fixed. Pair it with
  `--tag-suffix _sN` so each run gets its own folder. `src/run_seeds.sh` runs seeds 43 and 44 for all three backbones;
  `run_more.py --phases seeds` adds seeds 45 and 46 for mBART-50 and ByT5.
- `train.py --lr X` overrides the learning rate. Any run that uses it is a deviation and must be reported as one
  (the mT5 runs at 1e-3 are labelled that way; the specified 2e-4 runs are kept alongside them).
- `eval_combined.py` scores every trained seed on the combined test set, overall and per source.
- `robustness.py` scores every adapter on noise it was not trained on (2 and 3 times the rates, vowel dropping,
  phonetic spelling variants) without retraining.
- `decode_study.py` compares greedy and 4-beam decoding, with and without a length guard that replaces outputs under
  60% of the input length with a rule-based cleaning, and scores the rule-based cleaner (collapse letter runs) alone.
- `compare.py` ranks the seed-42 runs only; `seeds.py` aggregates every seed (mean and SD) and runs paired bootstraps on
  the CER difference between models, on the validation set and on the combined test set.
- `run_more.py` runs all of the above as one resumable queue in phases (`seeds data train combined studies report`);
  finished steps are skipped and a failing step does not stop the rest:

```bash
cd src
python run_more.py --phases seeds
python run_more.py --phases data train combined studies report --dakshina ../data/raw/dakshina_dataset_v1.0.tar
```

- `profile_project.py` records the dataset sizes and sentence lengths and the time and memory of every training run
  (`results/data/dataset_profile.json`, `results/run_times.json`); pass the console logs of `run_more.py` with
  `--queue-log` to include the step times of the longer evaluation and study steps.
- `collect_results.py` copies the metrics, predictions and summaries into `results/` (committed, 4 MB), and
  `build_report.py` turns them into the static page `report/index.html` (prose lives in `report/copy.json`). Open the
  file in a browser; it has no server and no dependencies beyond Google Fonts. Adapters (`outputs/`) and datasets
  (`data/`) are not committed.

## Publishing the results page (GitHub Pages)

The page is one self-contained file, `report/index.html` (its only outside request is Google Fonts). To serve it:

```bash
python src/publish_pages.py     # builds the local gh-pages branch: index.html and .nojekyll only
git push origin gh-pages
```

Then on GitHub open Settings, Pages, choose "Deploy from a branch", pick `gh-pages` and the `/ (root)` folder, and
save. The site appears at `https://<user>.github.io/<repository>/`. Run the two commands again after rebuilding the
page; an unchanged page adds no commit. The branch is built with git plumbing, so your working folder and current
branch are not touched.

## Our model: Manglish-ByT5 and Manglish-Tiny

The comparison picked ByT5 as the best backbone given enough data, with heavier noise as its weak spot. We used that
to train our own translator on the same training split (test sentences never seen), doing two tasks chosen by a
prefix: `clean:` (noisy Manglish to clean Manglish) and `ml:` (Manglish to Malayalam script, from Dakshina's
line-aligned romanised/native files plus its word lexicon).

| model | what it is | weights | runs |
|---|---|---|---|
| Manglish-ByT5 | ByT5-base, wider LoRA (attention + feed-forward, r 32), 4 epochs, fresh noise of all six robustness types every epoch, adapter merged | `outputs/ours_byt5/model` (~1.2 GB, plain `transformers` folder) | GPU or CPU |
| Manglish-Tiny | 6.5M-parameter character transformer trained from scratch on the same data and noise | `outputs/ours_tiny` (26 MB) + int8 ONNX (~7 MB) | CPU, or in the browser |

```bash
cd src
python run_ours.py                 # data -> train ByT5 (~4 h on a 6 GB laptop GPU) -> train Tiny -> ONNX -> eval -> demo
python translate.py --task clean "njaaan naaale varummm"
python translate.py --task ml --model tiny "njan nale varum"
cd .. && python app.py             # local web interface at http://127.0.0.1:7860
```

`eval_ours.py` scores both models on exactly the comparison's inputs: the 2,059-sentence combined test set (paired
bootstrap against every stored combined-data prediction), the 600-sentence robustness subsample under all six noise
conditions, and 658 held-out Dakshina sentences for the script task (against a rule-based transliterator). Results
go to `results/ours/` and the "Our model" section of the results page. Our models trained on the robustness noise
types; the comparison models did not, and the page says so.

### English: Manglish -> English, and English words in the script task

A third prefix, `en:`, translates Manglish to English, and `ml:` now translates English words typed into Manglish
instead of spelling them out ("njan tomorrow varum" -> ഞാൻ നാളെ വരും, not ടുമോറോ). No Manglish-English corpus exists,
so `en_data.py` makes one from about 212,000 Malayalam-English pairs (BPCC's human-translated sets, PMIndia, OPUS
Wikimedia and Tatoeba; download steps in `data/README.md`): each Malayalam word is written with a spelling real people
used in Dakshina's lexicon (rules for unknown words), and words whose English equivalent is in the pair's English
sentence can be swapped for it (a dictionary mined from the pairs) to imitate code-mixing. Training continues from
Manglish-ByT5 with the clean: and ml: rows replayed; a larger Tiny (about 20M parameters) is trained the same way for
the browser.

```bash
cd src
python run_ours.py --steps en_data train_byt5_en train_tiny_en export_en eval_en eval demo --force-eval
python translate.py --task en "njan tomorrow varum"
```

`eval_en.py` tests on IN22-Conv and IN22-Gen (AI4Bharat's benchmark, never trained on), written as plain, noisy and
code-mixed Manglish, against a pipeline that writes Malayalam script with our model and then translates it with
NLLB-200 (a baseline only; it is CC BY-NC and is not redistributed). Results go to `results/ours_en/`.

Results (single seed): script writing improved and English words in the script task are translated more often, but
direct English is weak.

| IN22 conversation, typed Manglish | BLEU | chrF |
|---|---|---|
| Manglish-Tiny + English script, then NLLB-200 | 22.1 | 47.6 |
| Manglish-ByT5 + English, direct | 9.3 | 33.3 |
| Manglish-Tiny + English, direct | 4.1 | 27.2 |
| NLLB-200 on the real Malayalam (ceiling) | 26.3 | 50.8 |

| Script task | Dakshina CER, clean / noisy input | English words translated (807 IN22 sentences) |
|---|---|---|
| Manglish-ByT5 / + English | 8.74 / 12.29 → 9.76 / 12.68 | 14.9% → 24.3% |
| Manglish-Tiny / + English | 7.60 / 11.02 → 7.43 / 10.56 | 16.9% → 35.3% |

Cleaning stays at 2.3% CER on the combined test for all four models. The direct English is usable for short everyday
sentences only, so English now takes two steps: our model writes Malayalam script, and a dedicated translator turns
that into English. `eval_translators.py` compared the candidates on the same IN22 sentences, all with beam 5
(`results/ours_en/translators.md`):

| Translator, BLEU / chrF | Conversation, typed Manglish | Conversation, real Malayalam | General, typed Manglish | General, real Malayalam |
|---|---|---|---|---|
| IndicTrans2 1B (MIT), chosen | 26.6 / 52.0 | 31.2 / 55.4 | 21.9 / 47.7 | 40.2 / 66.1 |
| IndicTrans2 distilled (MIT) | 25.9 / 51.6 | 30.5 / 55.1 | 20.6 / 46.5 | 38.2 / 64.6 |
| NLLB-200 distilled (CC BY-NC, baseline only) | 23.3 / 48.6 | 26.9 / 51.5 | 17.4 / 43.5 | 31.6 / 59.4 |
| Opus-MT ml-en (Apache 2.0) | 10.8 / 32.2 | 13.8 / 34.7 | 4.7 / 23.9 | 5.8 / 28.6 |

The gap between typed Manglish and real Malayalam comes from errors in our script step, so the script model was then
retrained for it: `train_tiny.py --en-file ours_en_train.jsonl --script-only --mlx-max 0 --init-from ours_tiny_en --tag
ours_tiny_script --epochs 2 --lr 3e-4` continues from Manglish-Tiny + English with the English task dropped and every
one of the 212,000 pairs as a script example, half of them plain Manglish (67 minutes). Through IndicTrans2 1B it raises
typed Manglish to 27.3 BLEU on conversation and 23.2 on general (from 26.6 and 21.9; bootstrap on sentence chrF +0.6,
95% CI +0.2 to +1.0, and +1.2, +0.9 to +1.5), cleans with 2.20% CER, writes script with 7.51 / 10.14% CER from clean /
noisy input, and turns 41% of English words into the right Malayalam word (35% before).

People also type the same sounds in casual ways ("kayichu" for "kazhichu", "jan" for "njan", "aan" for "aanu"), which
the standard romanisations in the training data never show. `noise.py`'s `dialect_variants` writes such spellings
(zh as y, l or z; nj as j; a first v as w; a final u dropped; cch and tth simplified), and `train_tiny.py --dialect`
puts them in a quarter of the script inputs. Continuing from the script-focused Tiny for 2 epochs (`--init-from
ours_tiny_script --tag ours_tiny_dialect`) gives the current default Tiny:

| First step (then IndicTrans2 1B) | English, conversation: typed / noisy / dialect | English, general: typed / noisy / dialect | Script CER: clean / noisy / dialect | Cleaning CER |
|---|---|---|---|---|
| Script-focused Tiny | 27.3 / 23.4 / 26.0 | 23.2 / 18.0 / 23.1 | 7.51 / 10.14 / 7.91 | 2.20 |
| + dialect spellings | **27.6 / 24.1 / 27.3** | **23.5 / 18.4 / 23.1** | **7.17 / 9.73 / 7.33** | **2.15** |

On dialect-spelled conversation the gain is +1.2 sentence chrF (95% CI +0.8 to +1.7); on general text it is within
noise. The dialect test inputs come from the same rules as the training, so they show the rules were learned, not how
real chat scores. Script output also goes through end-punctuation handling now: the input's final punctuation is set
aside, the script is written without it (as in training) and the punctuation is put back.
To run the chain:

```bash
pip install --target .deps_mt --no-deps -r requirements-translator.txt
python app.py
python src/pipeline.py "naale mazha peyyumo"
```

The translator is gated: request access at https://huggingface.co/ai4bharat/indictrans2-indic-en-1B, then download it
with `hf download ai4bharat/indictrans2-indic-en-1B --exclude "pytorch_model.bin"`. `.deps_mt` holds the older
transformers its custom code needs; the rest of the project keeps its own.

### Sentiment and emotion: a mood head on Manglish-Tiny

Every line also gets a sentiment (positive, negative, mixed, neutral) and an emotion (joy, love, sadness, anger, fear,
surprise, neutral). `src/mood.py` adds a small head (one transformer layer, mean + max pooling, two classifiers; 2.1M
parameters, 2.1 MB as int8 ONNX) on the Tiny script model's encoder. The encoder is frozen, so cleaning and script
outputs do not change. Training data (`src/mood_data.py`):

* **YouTube comments.** About 10,000 Manglish comments from [DravidianCodeMix](https://zenodo.org/record/4750858)
  (Chakravarthi et al., 2021, CC BY 4.0) with human sentiment labels (unknown_state becomes neutral; comments in
  Malayalam script and not-malayalam ones are left out). No Manglish emotion data exists, so emotion labels are silver:
  the comment goes through our English pipeline and the English is scored by the GoEmotions classifier
  `SamLowe/roberta-base-go_emotions` (MIT), its 28 labels grouped into our 7.
* **Everyday sentences** (`--pairs`). The comments are all about film trailers, so 20,700 sentences from the
  Manglish-English pairs are added, labelled by the same classifier on their human English (kept only when it is sure:
  emotion ≥ 0.5, neutral ≥ 0.7; at most 4,000 per emotion). Sentiment follows a clear emotion; these rows never say
  "mixed".

```bash
cd src
python mood_data.py && python mood_data.py --pairs
python mood.py train --pairs && python mood.py eval && python mood.py export
python mood.py predict "enikku ninne othiri ishtamaanu" "enikku pedi aakunnu"
```

Test results (`results/ours_mood/mood.md`; macro-F1, the baseline is a character 1-4-gram logistic regression trained
on the same rows):

| Test set | Sentiment: ours / baseline | Emotion: ours / baseline |
|---|---|---|
| YouTube comments (1,040; human sentiment, silver emotion) | 0.62 / 0.63 | 0.38 / 0.42 |
| Everyday sentences (1,033; silver) | **0.76** / 0.70 | **0.70** / 0.67 |

Trained on comments only, the head scored 0.65 / 0.42 on comments but 0.36 / 0.30 on everyday sentences, so the
everyday rows were kept. Limits: emotion labels are machine-made (on the comments they come through a rough
translation), the everyday test shares its labeller with training, and fear has under 500 examples. Sentences like
"nee illathe enikku jeevikkan pattilla" (I can't live without you) still come out as anger, not love. For a real
check, label `data/mood_hand.csv` (300 sentences: half IN22 conversation, half comments; columns sentiment and
emotion, any can be blank) and run `python mood.py eval --hand ../data/mood_hand.csv`.

The app shows the mood next to every output, and the browser demo does too when the model folder also holds
`mood.int8.onnx` and `mood_config.json`.

### Online translators for comparison

`src/eval_online.py` scores Google Cloud Translation and Azure Translator on the same IN22 inputs as
`eval_translators.py`, so we know how far IndicTrans2 is from a commercial service. Put the keys in `secrets.env` in
the project folder (git-ignored), one per line:

```
GOOGLE_TRANSLATE_KEY=...
AZURE_TRANSLATOR_KEY=...
AZURE_TRANSLATOR_REGION=centralindia
```

`python src/eval_online.py --services google azure --dry-run` prints how many characters would be sent. Every
translation is cached in `outputs/online_mt/`, and a run that would take a month past the free allowance (Google
500,000 characters, Azure 2,000,000) stops before sending anything; `--max-month-chars` raises the limit.

Azure Translator against IndicTrans2 1B (BLEU / chrF; "from our script" is the Malayalam our current Tiny wrote from
Manglish; 844,000 characters, inside Azure's free tier; difference is the paired bootstrap on sentence chrF):

| IN22 set, input | IndicTrans2 1B | Azure | Azure minus IndicTrans2, chrF (95% CI) |
|---|---|---|---|
| Conversation, real Malayalam | 31.2 / 55.4 | 31.6 / 56.6 | +1.7 (+1.0 to +2.4) |
| Conversation, from our script (typed) | 27.6 / 52.8 | 29.0 / 54.6 | +2.6 (+1.9 to +3.4) |
| Conversation, from our script (noisy / mixed / casual) | 24.1 / 27.3 / 27.3 BLEU | 25.7 / 28.3 / 28.6 BLEU | +2.2 to +2.6 |
| General, real Malayalam | 40.2 / 66.1 | 36.9 / 64.5 | -1.6 (-2.2 to -1.0) |
| General, from our script (typed) | 23.5 / 49.2 | 23.2 / 49.1 | -0.3 (-1.0 to +0.3) |

Azure is ahead on conversation by about 1.5 BLEU, behind on formal text from real Malayalam, and level on formal text
from our script. A commercial translator is therefore not much better than the open one, and on general text most of
what is lost between real Malayalam (40.2) and Manglish (23.5) is lost in our script step, not in the translation.

### Free hosting

* **Browser demo (no server, no model on the site):** `python src/build_demo.py` then `python src/publish_pages.py` adds
  `demo/` to the gh-pages branch, at `https://<user>.github.io/<repository>/demo/`. The visitor picks the model folder
  on their own PC and Manglish-Tiny runs in their browser with onnxruntime-web.
* **Weights:** `python src/publish_hub.py --repo <hf-user>/manglish-translator` builds `outputs/hub/` (both models and
  a model card) and `outputs/space/` (the same browser demo as a static Space). Upload with your own token:

```bash
hf auth login
hf upload <hf-user>/manglish-translator outputs/hub . --repo-type model
hf repos create <hf-user>/manglish-translator-demo --type space --space-sdk static
hf upload <hf-user>/manglish-translator-demo outputs/space . --repo-type space
```

  Static Spaces are free; Gradio Spaces on free CPU now need a Hugging Face PRO account. With one,
  `publish_hub.py --space-sdk gradio` builds a Space that serves both models (it downloads the weights from the model
  repo). Build the demo with `--results`, `--space` and `--weights` links before `publish_hub.py`, so both copies of
  the demo point to them.

The weights are not published yet. The demo at https://swyam7980.github.io/manglish_dae/demo/ holds no model: it asks
for the model folder on your PC (`outputs/ours_tiny_dialect/onnx`) and runs it in the browser.

**Results** (single seed; full tables in `results/ours/ours_summary.md`): on the 2,059-sentence combined test both models
reach 2.3% CER against 3.5% for the best comparison model (ByT5 + data); Manglish to Malayalam script on 658 held-out
Dakshina sentences: CER 8.7 (ByT5) and 7.6 (Tiny) against 38.2 for a rule-based transliterator. Our models trained on
the robustness noise types, so their robustness scores are not comparable with the comparison models'.

## Tests

`pytest tests` runs unit tests (noise, metrics, data prep) and an offline end-to-end wiring test on tiny randomly
initialised models (no downloads). They verify the plumbing, not model quality; real results need the real weights.
`tests/test_ours.py` covers our models: script-pair alignment, the noise mix, Tiny training, ONNX parity with
PyTorch, and the ByT5 train-merge-reload path.

## Limits of the study

Synthetic noise only (plus two unseen synthetic types in the robustness test), one split per protocol, no translation
claim. The small-data models ran five seeds; the models trained on the combined data ran once, so their ranking
rests on a large test set but not on seed variation. Two of the three datasets are caption-style; Dakshina is formal
Wikipedia text. If models are within seed-to-seed variation, report that instead of declaring a winner.
