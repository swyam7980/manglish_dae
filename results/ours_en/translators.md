# Second-stage translators (BLEU / chrF, beam 5)

## in22_conv

| system | licence | real Malayalam | Tiny, typed | Tiny, noisy | Tiny, mixed | ByT5, typed | ByT5, noisy | tiny_dialect_dialect | tiny_dialect_mixed | tiny_dialect_noisy | tiny_dialect_typed | tiny_script_dialect | tiny_script_mixed | tiny_script_noisy | tiny_script_typed | tiny_subs_dialect | tiny_subs_mixed | tiny_subs_noisy | tiny_subs_typed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it2_dist | MIT | 30.5 / 55.1 | 25.9 / 51.6 | 21.2 / 46.9 | 25.4 / 51.1 | 25.7 / 51.2 | 21.1 / 46.7 | - | - | - | - | - | - | - | - | - | - | - | - |
| it2_1b | MIT | 31.2 / 55.4 | 26.6 / 52.0 | 22.5 / 47.7 | 26.2 / 51.5 | 25.8 / 51.2 | 21.8 / 47.0 | 27.1 / 52.6 | 27.0 / 52.5 | 24.2 / 49.6 | 27.5 / 52.9 | 25.9 / 51.4 | 27.1 / 52.4 | 23.4 / 48.7 | 27.3 / 52.6 | 28.4 / 53.5 | 28.0 / 53.3 | 25.8 / 50.7 | 28.5 / 53.6 |
| opus | Apache-2.0 | 13.8 / 34.7 | 10.8 / 32.2 | 8.9 / 29.6 | 10.6 / 31.8 | 10.4 / 31.7 | 8.1 / 29.1 | - | - | - | - | - | - | - | - | - | - | - | - |
| nllb | CC BY-NC 4.0 | 26.9 / 51.5 | 23.3 / 48.6 | 19.5 / 44.1 | 22.6 / 48.0 | 22.7 / 48.1 | 19.0 / 44.0 | - | - | - | - | - | - | - | - | - | - | - | - |
| it2_1b_lora | MIT (our fine-tune) | 27.3 / 53.9 | - | - | - | - | - | - | - | - | - | - | - | - | - | 25.5 / 52.6 | 25.1 / 52.3 | 23.3 / 49.9 | 25.6 / 52.7 |
| it2_1b_lora2 | MIT (our fine-tune) | 28.2 / 54.0 | - | - | - | - | - | - | - | - | - | - | - | - | - | 25.2 / 52.2 | 24.9 / 51.9 | 23.3 / 49.5 | 25.3 / 52.3 |
| it2_1b_lora3 | MIT (our fine-tune) | 31.7 / 55.8 | - | - | - | - | - | - | - | - | - | - | - | - | - | 28.2 / 53.5 | 27.9 / 53.2 | 25.9 / 50.9 | 28.2 / 53.6 |
| it2_1b_lora4 | MIT (our fine-tune) | 30.7 / 55.1 | - | - | - | - | - | - | - | - | - | - | - | - | - | 28.7 / 53.9 | 28.3 / 53.6 | 26.4 / 51.2 | 28.8 / 54.0 |
| azure | Azure API (paid) | 31.6 / 56.6 | - | - | - | - | - | 28.6 / 54.2 | 28.3 / 54.1 | 25.7 / 50.9 | 29.0 / 54.6 | - | - | - | - | - | - | - | - |

## in22_gen

| system | licence | real Malayalam | Tiny, typed | Tiny, noisy | Tiny, mixed | ByT5, typed | ByT5, noisy | tiny_dialect_dialect | tiny_dialect_mixed | tiny_dialect_noisy | tiny_dialect_typed | tiny_script_dialect | tiny_script_mixed | tiny_script_noisy | tiny_script_typed | tiny_subs_dialect | tiny_subs_mixed | tiny_subs_noisy | tiny_subs_typed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it2_dist | MIT | 38.2 / 64.6 | 20.6 / 46.5 | 15.7 / 40.2 | 19.7 / 45.9 | 20.1 / 45.7 | 16.9 / 41.8 | - | - | - | - | - | - | - | - | - | - | - | - |
| it2_1b | MIT | 40.2 / 66.1 | 21.9 / 47.7 | 16.7 / 41.1 | 21.1 / 47.1 | 21.5 / 46.7 | 18.0 / 42.9 | 31.9 / 61.4 | 31.6 / 61.3 | 29.1 / 58.5 | 32.6 / 61.8 | 23.1 / 48.7 | 22.3 / 47.9 | 18.0 / 42.6 | 23.2 / 48.7 | 32.3 / 61.8 | 32.2 / 61.8 | 29.2 / 58.7 | 33.0 / 62.1 |
| opus | Apache-2.0 | 5.8 / 28.6 | 4.7 / 23.9 | 3.8 / 21.3 | 4.3 / 23.4 | 4.8 / 23.3 | 3.9 / 21.8 | - | - | - | - | - | - | - | - | - | - | - | - |
| nllb | CC BY-NC 4.0 | 31.6 / 59.4 | 17.4 / 43.5 | 13.2 / 37.7 | 16.9 / 43.1 | 16.8 / 42.0 | 14.5 / 39.0 | - | - | - | - | - | - | - | - | - | - | - | - |
| it2_1b_lora | MIT (our fine-tune) | 31.5 / 63.3 | - | - | - | - | - | - | - | - | - | - | - | - | - | 27.6 / 60.4 | 26.9 / 60.0 | 25.0 / 57.6 | 27.9 / 60.6 |
| it2_1b_lora2 | MIT (our fine-tune) | 31.4 / 63.3 | - | - | - | - | - | - | - | - | - | - | - | - | - | 27.4 / 60.4 | 27.2 / 60.2 | 24.9 / 57.6 | 27.9 / 60.8 |
| it2_1b_lora3 | MIT (our fine-tune) | 40.4 / 66.0 | - | - | - | - | - | - | - | - | - | - | - | - | - | 34.2 / 62.4 | 33.0 / 61.9 | 30.3 / 59.0 | 34.5 / 62.7 |
| it2_1b_lora4 | MIT (our fine-tune) | 40.3 / 66.0 | - | - | - | - | - | - | - | - | - | - | - | - | - | 33.5 / 62.1 | 32.8 / 61.9 | 30.2 / 59.2 | 33.9 / 62.5 |
| azure | Azure API (paid) | 36.9 / 64.5 | - | - | - | - | - | 22.9 / 49.1 | 22.3 / 48.8 | 18.0 / 43.1 | 23.2 / 49.1 | - | - | - | - | - | - | - | - |

Paired bootstrap on sentence chrF (first minus second, positive favours the first):

- in22_conv/gold: azure - it2_1b: +1.65 (95% CI +0.99 to +2.37)
- in22_conv/tiny_dialect_typed: azure - it2_1b: +2.63 (95% CI +1.89 to +3.36)
- in22_conv/tiny_dialect_noisy: azure - it2_1b: +2.24 (95% CI +1.57 to +2.95)
- in22_conv/tiny_dialect_mixed: azure - it2_1b: +2.38 (95% CI +1.68 to +3.12)
- in22_conv/tiny_dialect_dialect: azure - it2_1b: +2.58 (95% CI +1.85 to +3.29)
- in22_gen/gold: azure - it2_1b: -1.58 (95% CI -2.20 to -1.02)
- in22_gen/tiny_dialect_typed: azure - it2_1b: -0.32 (95% CI -0.95 to +0.28)
- in22_gen/tiny_dialect_noisy: azure - it2_1b: -0.13 (95% CI -0.70 to +0.45)
- in22_gen/tiny_dialect_mixed: azure - it2_1b: -0.24 (95% CI -0.84 to +0.31)
- in22_gen/tiny_dialect_dialect: azure - it2_1b: -0.20 (95% CI -0.76 to +0.40)
- in22_conv/gold: it2_1b - it2_dist: +0.22 (95% CI -0.31 to +0.76)
- in22_conv/tiny_typed: it2_1b - it2_dist: +0.13 (95% CI -0.45 to +0.70)
- in22_conv/gold: it2_1b - opus: +16.90 (95% CI +15.80 to +17.97)
- in22_conv/tiny_typed: it2_1b - opus: +16.09 (95% CI +14.87 to +17.16)
- in22_conv/gold: it2_1b - nllb: +3.41 (95% CI +2.60 to +4.20)
- in22_conv/tiny_typed: it2_1b - nllb: +2.33 (95% CI +1.54 to +3.08)
- in22_conv/gold: it2_1b - it2_1b_lora: +1.44 (95% CI +0.73 to +2.11)
- in22_conv/tiny_subs_typed: it2_1b - it2_1b_lora: +0.55 (95% CI -0.08 to +1.18)
- in22_conv/gold: it2_1b - it2_1b_lora2: +1.07 (95% CI +0.41 to +1.67)
- in22_conv/tiny_subs_typed: it2_1b - it2_1b_lora2: +1.40 (95% CI +0.68 to +2.12)
- in22_conv/gold: it2_1b - it2_1b_lora3: -0.69 (95% CI -1.28 to -0.09)
- in22_conv/tiny_subs_typed: it2_1b - it2_1b_lora3: -0.04 (95% CI -0.65 to +0.58)
- in22_conv/gold: it2_1b - it2_1b_lora4: +0.13 (95% CI -0.50 to +0.71)
- in22_conv/tiny_subs_typed: it2_1b - it2_1b_lora4: -0.85 (95% CI -1.44 to -0.21)
- in22_conv/typed: it2_1b from byt5 - it2_1b from tiny: -0.46 (95% CI -0.93 to +0.01)
- in22_conv/dialect: it2_1b from tiny_dialect - it2_1b from tiny_script: +1.25 (95% CI +0.80 to +1.71)
- in22_conv/typed: it2_1b from tiny_dialect - it2_1b from tiny: +1.01 (95% CI +0.56 to +1.47)
- in22_conv/typed: it2_1b from tiny_script - it2_1b from tiny: +0.57 (95% CI +0.17 to +0.98)
- in22_conv/dialect: it2_1b from tiny_subs - it2_1b from tiny_script: +2.56 (95% CI +1.97 to +3.11)
- in22_conv/typed: it2_1b from tiny_subs - it2_1b from tiny: +2.07 (95% CI +1.52 to +2.64)
- in22_conv/gold: it2_1b_lora3 - it2_1b_lora4: +0.82 (95% CI +0.19 to +1.46)
- in22_conv/tiny_subs_typed: it2_1b_lora3 - it2_1b_lora4: -0.82 (95% CI -1.51 to -0.15)
- in22_conv/tiny_subs_noisy: it2_1b_lora3 - it2_1b_lora4: -0.60 (95% CI -1.21 to +0.01)
- in22_conv/tiny_subs_mixed: it2_1b_lora3 - it2_1b_lora4: -0.84 (95% CI -1.55 to -0.16)
- in22_conv/tiny_subs_dialect: it2_1b_lora3 - it2_1b_lora4: -0.79 (95% CI -1.48 to -0.12)
- in22_gen/gold: it2_1b - it2_dist: +1.43 (95% CI +0.99 to +1.90)
- in22_gen/tiny_typed: it2_1b - it2_dist: +1.26 (95% CI +0.84 to +1.67)
- in22_gen/gold: it2_1b - opus: +36.35 (95% CI +35.48 to +37.34)
- in22_gen/tiny_typed: it2_1b - opus: +26.61 (95% CI +25.60 to +27.54)
- in22_gen/gold: it2_1b - nllb: +6.55 (95% CI +5.85 to +7.21)
- in22_gen/tiny_typed: it2_1b - nllb: +4.58 (95% CI +3.95 to +5.25)
- in22_gen/gold: it2_1b - it2_1b_lora: +2.50 (95% CI +2.04 to +2.93)
- in22_gen/tiny_subs_typed: it2_1b - it2_1b_lora: +1.62 (95% CI +1.16 to +2.10)
- in22_gen/gold: it2_1b - it2_1b_lora2: +2.27 (95% CI +1.84 to +2.68)
- in22_gen/tiny_subs_typed: it2_1b - it2_1b_lora2: +1.30 (95% CI +0.87 to +1.72)
- in22_gen/gold: it2_1b - it2_1b_lora3: -0.10 (95% CI -0.46 to +0.27)
- in22_gen/tiny_subs_typed: it2_1b - it2_1b_lora3: -0.62 (95% CI -1.05 to -0.20)
- in22_gen/gold: it2_1b - it2_1b_lora4: +0.03 (95% CI -0.36 to +0.42)
- in22_gen/tiny_subs_typed: it2_1b - it2_1b_lora4: -0.33 (95% CI -0.78 to +0.05)
- in22_gen/typed: it2_1b from byt5 - it2_1b from tiny: -0.83 (95% CI -1.28 to -0.40)
- in22_gen/dialect: it2_1b from tiny_dialect - it2_1b from tiny_script: +8.33 (95% CI +7.55 to +9.15)
- in22_gen/typed: it2_1b from tiny_dialect - it2_1b from tiny: +9.66 (95% CI +8.87 to +10.44)
- in22_gen/typed: it2_1b from tiny_script - it2_1b from tiny: +1.17 (95% CI +0.81 to +1.50)
- in22_gen/dialect: it2_1b from tiny_subs - it2_1b from tiny_script: +8.63 (95% CI +7.83 to +9.41)
- in22_gen/typed: it2_1b from tiny_subs - it2_1b from tiny: +9.98 (95% CI +9.23 to +10.80)
- in22_gen/gold: it2_1b_lora3 - it2_1b_lora4: +0.13 (95% CI -0.17 to +0.43)
- in22_gen/tiny_subs_typed: it2_1b_lora3 - it2_1b_lora4: +0.29 (95% CI -0.02 to +0.60)
- in22_gen/tiny_subs_noisy: it2_1b_lora3 - it2_1b_lora4: -0.03 (95% CI -0.36 to +0.26)
- in22_gen/tiny_subs_mixed: it2_1b_lora3 - it2_1b_lora4: +0.15 (95% CI -0.16 to +0.46)
- in22_gen/tiny_subs_dialect: it2_1b_lora3 - it2_1b_lora4: +0.38 (95% CI +0.06 to +0.71)
