# Sentiment of the final English (cardiffnlp/twitter-roberta-base-sentiment-latest)

DravidianCodeMix Malayalam test, Latin-script comments: 953 comments with a positive, negative or neutral human label, sent through Manglish-Tiny -> Malayalam script -> IndicTrans2 1B (beam 5) -> English.

| | accuracy | macro-F1 |
|---|---|---|
| Cardiff Twitter RoBERTa on our English | 0.496 | 0.460 |
| always positive | 0.462 | 0.211 |

F1 per class: negative 0.37 (162), neutral 0.58 (351), positive 0.43 (440)

The 87 mixed-feelings comments were labelled: negative 16, neutral 55, positive 16.
