---
library_name: laya
base_model: convaiinnovations/laya
tags: [laya, medical-imaging, anomaly-detection, finding-cards]
---
# laya-cards-v5

Laya fine-tuned (RLCD) to read machine-generated **finding cards** from the MedIAnomaly benchmark (7 datasets, 5 modalities) and answer
five typed questions: `is_anomaly`, `severity`, `side`, `zone`, `review`. It reads the card text, **not pixels**: an anomaly detector
(PatchCore-style, fitted per modality on normal images) has to produce the card first. Research use only, not a medical device.

- base checkpoint: `typed-decisions` | max_len 512 | card variant: `baseline` | card v2: True | card v3 (extra scorers): True
- epochs finished: 3 / 3 | best epoch 2 | best val balanced CE 0.5991026390707523
- calibration temperatures (choice, score, noul): [1.0504522323608398, 1.069383978843689, 1.2332241535186768]
- config signature: `46562a0e99e9`

```python
import laya, json
from huggingface_hub import snapshot_download       # private repo: set HF_TOKEN / huggingface-cli login first
agent = laya.Agent(snapshot_download("MohamedAhmedAE/laya-cards-v5"), device="cuda")
Q = json.load(open("card_questions.json"))["questions"]
agent.predict({"finding_card": card_text}, Q)
```


## Evaluation (baseline_v5, 1140 untouched test cards)

| method | ROC-AUC | PR-AUC | F1@0.5 | Brier (lower is better) | ECE (lower is better) | review AUC | severity acc | side acc | zone acc |
|---|---|---|---|---|---|---|---|---|---|
| laya_ft | 0.829 | 0.842 | 0.769 | 0.171 | 0.055 | 0.961 | 1.000 | 1.000 | 1.000 |
| laya_base | 0.623 | 0.659 | 0.698 | 0.271 | 0.180 | 0.544 | 0.559 | 0.509 | 0.572 |
| z_only_logistic (ref) | 0.775 | 0.772 | 0.721 | 0.193 | 0.045 | 0.917 | - | - | - |
| card_numbers_logistic (ref) | 0.814 | 0.829 | 0.778 | 0.174 | 0.043 | 0.953 | - | - | - |
| laya_ft_cal | 0.827 | 0.837 | 0.775 | 0.169 | 0.038 | 0.961 | 1.000 | 1.000 | 1.000 |
| laya_ft_stack | 0.830 | 0.843 | 0.766 | 0.167 | 0.034 | 0.961 | - | - | - |

The `(ref)` rows are logistic regressions on numbers parsed from the card; they are not language models.
