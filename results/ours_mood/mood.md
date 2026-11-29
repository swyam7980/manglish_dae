# Mood head on Manglish-Tiny

Trained on 26,801 rows (DravidianCodeMix comments + everyday sentences); the baseline sees the same rows.

## Comments (1,040 sentences)

DravidianCodeMix test: Manglish YouTube comments; human sentiment, silver emotion (GoEmotions on our machine translation).

| system | sentiment acc | sentiment macro-F1 | emotion acc | emotion macro-F1 |
|---|---|---|---|---|
| Manglish-Tiny mood head | 0.667 | 0.620 | 0.709 | 0.383 |
| char n-gram logistic regression | 0.689 | 0.627 | 0.716 | 0.420 |
| majority class | 0.423 | 0.149 | 0.644 | 0.112 |

Sentiment F1 per class (ours): positive 0.74 (440), negative 0.58 (162), mixed 0.50 (87), neutral 0.65 (351)

Emotion F1 per class (ours): joy 0.35 (123), love 0.55 (40), sadness 0.16 (29), anger 0.20 (31), fear 0.00 (1), surprise 0.59 (145), neutral 0.82 (669)

## Everyday (1,033 sentences)

everyday sentences held out from the Manglish-English pairs; silver labels (GoEmotions on the human English).

| system | sentiment acc | sentiment macro-F1 | emotion acc | emotion macro-F1 |
|---|---|---|---|---|
| Manglish-Tiny mood head | 0.772 | 0.760 | 0.726 | 0.699 |
| char n-gram logistic regression | 0.712 | 0.699 | 0.683 | 0.668 |
| majority class | 0.399 | 0.190 | 0.192 | 0.046 |

Sentiment F1 per class (ours): positive 0.80 (328), negative 0.84 (297), neutral 0.65 (198)

Emotion F1 per class (ours): joy 0.65 (197), love 0.71 (133), sadness 0.78 (196), anger 0.59 (75), fear 0.64 (29), surprise 0.86 (205), neutral 0.66 (198)
