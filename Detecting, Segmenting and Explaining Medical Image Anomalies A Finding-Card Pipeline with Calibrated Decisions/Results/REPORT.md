# MedIAnomaly: Laya + YOLO-seg anomaly pipeline, report `baseline_v5`
Generated 2026-12-06T19:53:16. Research use only, not a medical device.

## Where the models are
- Laya (fine-tuned, with detectors and evaluation): https://huggingface.co/MohamedAhmedAE/laya-cards-v5
- YOLO-seg lesion segmenter: https://huggingface.co/MohamedAhmedAE/medianomaly-yolo-seg
- Weights & Biases: project `laya-cards` (runs `eval-*` and `system-*`)

## Targets
| goal | result | status |
|---|---|---|
| YOLO-seg OOF image AUROC >= 0.99 (brats2021) | 0.9912 | MET |
| Laya overall accuracy over the 5 questions >= 0.92 (test) | 0.9254 | MET |
| Laya `val_acc` in the training log (best epoch 2) | 0.9184210526315789 | log value |

**Read the 92% correctly:** severity, side and zone are written on the finding card and are read at ~1.00, so they lift the 5-question mean. The actual anomaly decision is `is_anomaly`: accuracy 0.742, ROC-AUC 0.829 (Laya) and system accuracy 0.784.

## Scoreboard (test cards, n = 1140)
| method | n | accuracy@0.5 | precision@0.5 | recall@0.5 | F1@0.5 | ROC-AUC | PR-AUC | Brier (lower is better) | ECE (lower is better) | review AUC | severity acc | severity within-1 | side acc | zone acc | latency ms/card (p50) | $ per 1k cards |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| laya_ft | 1140 | 0.742 | 0.742 | 0.798 | 0.769 | 0.829 | 0.842 | 0.171 | 0.055 | 0.961 | 1.000 | 1.000 | 1.000 | 1.000 | 80.832 | 0.000 |
| laya_base | 1140 | 0.538 | 0.538 | 0.992 | 0.698 | 0.623 | 0.659 | 0.271 | 0.180 | 0.544 | 0.559 | 0.675 | 0.509 | 0.572 | 89.661 | 0.000 |
| z_only_logistic (ref) | 1140 | 0.696 | 0.715 | 0.726 | 0.721 | 0.775 | 0.772 | 0.193 | 0.045 | 0.917 | - | - | - | - | 0.000 | 0.000 |
| card_numbers_logistic (ref) | 1140 | 0.745 | 0.732 | 0.829 | 0.778 | 0.814 | 0.829 | 0.174 | 0.043 | 0.953 | - | - | - | - | 0.000 | 0.000 |
| laya_ft_cal | 1140 | 0.749 | 0.749 | 0.803 | 0.775 | 0.827 | 0.837 | 0.169 | 0.038 | 0.961 | 1.000 | 1.000 | 1.000 | 1.000 | 80.832 | 0.000 |
| laya_ft_stack | 1140 | 0.744 | 0.753 | 0.780 | 0.766 | 0.830 | 0.843 | 0.167 | 0.034 | 0.961 | - | - | - | - | 80.832 | 0.000 |

## is_anomaly ROC-AUC per dataset
| dataset | card_numbers_logistic (ref) | laya_base | laya_ft | laya_ft_cal | laya_ft_stack | z_only_logistic (ref) |
|---|---|---|---|---|---|---|
| braintumor | 0.936 | 0.806 | 0.935 | 0.935 | 0.934 | 0.916 |
| brats2021 | 0.809 | 0.701 | 0.817 | 0.817 | 0.808 | 0.823 |
| camelyon16 | 0.751 | 0.633 | 0.765 | 0.765 | 0.781 | 0.712 |
| isic2018_task3 | 0.655 | 0.499 | 0.681 | 0.681 | 0.684 | 0.641 |
| lag | 0.839 | 0.492 | 0.838 | 0.838 | 0.838 | 0.804 |
| rsna | 0.834 | 0.787 | 0.849 | 0.849 | 0.853 | 0.807 |
| vincxr | 0.750 | 0.520 | 0.781 | 0.781 | 0.782 | 0.663 |

## Whole system per dataset (calibrated Laya; Laya + YOLO-seg fused where masks exist)
| dataset | modality | n_test | patchcore_z | laya | laya_acc | laya_cal_acc | laya_cal_brier | laya_brier | final_acc | final_ece | yolo | fused | fused_acc | fused_minus_laya | ci_lo | ci_hi | fused_brier | fused_ece |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| braintumor | brain MRI | 150 | 0.916 | 0.935 | 0.833 | 0.840 | 0.112 | 0.116 | 0.840 | 0.079 | - | - | - | - | - | - | - | - |
| brats2021 | brain MRI | 240 | 0.823 | 0.817 | 0.767 | 0.792 | 0.154 | 0.157 | 0.958 | 0.039 | 0.989 | 0.988 | 0.958 | 0.171 | 0.114 | 0.223 | 0.033 | 0.039 |
| camelyon16 | histopathology patch | 150 | 0.712 | 0.765 | 0.713 | 0.713 | 0.195 | 0.195 | 0.713 | 0.074 | - | - | - | - | - | - | - | - |
| isic2018_task3 | dermoscopy image | 150 | 0.641 | 0.681 | 0.633 | 0.613 | 0.219 | 0.217 | 0.613 | 0.070 | - | - | - | - | - | - | - | - |
| lag | retinal fundus photograph | 150 | 0.804 | 0.838 | 0.767 | 0.780 | 0.158 | 0.159 | 0.780 | 0.090 | - | - | - | - | - | - | - | - |
| rsna | chest X-ray | 150 | 0.807 | 0.849 | 0.787 | 0.773 | 0.161 | 0.166 | 0.773 | 0.098 | - | - | - | - | - | - | - | - |
| vincxr | chest X-ray | 150 | 0.663 | 0.781 | 0.680 | 0.707 | 0.195 | 0.194 | 0.707 | 0.055 | - | - | - | - | - | - | - | - |

## YOLO-seg vs PatchCore map (brats2021, card images, out-of-fold)
| metric | YOLO-seg out-of-fold (supervised) | PatchCore map (anomaly-only) |
|---|---|---|
| image AUROC (card images) | 0.992 | 0.808 |
| detection rate on abnormal | 0.961 | 0.507 |
| false-alarm rate on normal | 0.030 | 0.117 |
| mean Dice (abnormal with mask) | 0.854 | 0.404 |
| pointing hit (abnormal with mask) | 0.924 | 0.614 |

## AUROC with 95% bootstrap CI per dataset
| dataset | method | n | auroc | ci_lo | ci_hi | ap |
|---|---|---|---|---|---|---|
| braintumor | PatchCore z | 150 | 0.916 | 0.865 | 0.953 | 0.912 |
| braintumor | Laya | 150 | 0.935 | 0.890 | 0.968 | 0.920 |
| braintumor | System | 150 | 0.935 | 0.890 | 0.968 | 0.920 |
| brats2021 | PatchCore z | 240 | 0.823 | 0.761 | 0.881 | 0.889 |
| brats2021 | Laya | 240 | 0.817 | 0.763 | 0.874 | 0.913 |
| brats2021 | System | 240 | 0.988 | 0.974 | 0.997 | 0.996 |
| brats2021 | YOLO-seg | 240 | 0.989 | 0.977 | 0.997 | 0.996 |
| camelyon16 | PatchCore z | 150 | 0.712 | 0.629 | 0.797 | 0.637 |
| camelyon16 | Laya | 150 | 0.765 | 0.686 | 0.840 | 0.722 |
| camelyon16 | System | 150 | 0.765 | 0.686 | 0.840 | 0.722 |
| isic2018_task3 | PatchCore z | 150 | 0.641 | 0.557 | 0.727 | 0.544 |
| isic2018_task3 | Laya | 150 | 0.681 | 0.597 | 0.764 | 0.568 |
| isic2018_task3 | System | 150 | 0.681 | 0.597 | 0.764 | 0.568 |
| lag | PatchCore z | 150 | 0.804 | 0.726 | 0.871 | 0.723 |
| lag | Laya | 150 | 0.838 | 0.765 | 0.897 | 0.798 |
| lag | System | 150 | 0.838 | 0.765 | 0.897 | 0.798 |
| rsna | PatchCore z | 150 | 0.807 | 0.737 | 0.869 | 0.791 |
| rsna | Laya | 150 | 0.849 | 0.788 | 0.906 | 0.851 |
| rsna | System | 150 | 0.849 | 0.788 | 0.906 | 0.851 |
| vincxr | PatchCore z | 150 | 0.663 | 0.578 | 0.749 | 0.647 |
| vincxr | Laya | 150 | 0.781 | 0.709 | 0.854 | 0.791 |
| vincxr | System | 150 | 0.781 | 0.709 | 0.854 | 0.791 |

## Caveats
- About 150 test cards per dataset: per-dataset AUROC has a wide CI (see the CI table); only the pooled differences are statistically supported.
- Laya reads the finding card, not pixels. It is at the ceiling of the numbers on the card (see the headroom table), so more gains need new evidence on the card.
- YOLO-seg is supervised (trained on masks) and exists only for datasets that ship masks (BraTS2021 here); its numbers are out-of-fold and are not comparable with unsupervised anomaly detection.
- Severity / side / zone come from detector percentiles and the image grid, not from clinicians. Detectors are fitted per dataset on that dataset's normal images.

## Files
- `tables/`, `figures/`: extra evaluation (E1-E7).
- `eval_results_*/`: per-method predictions, scoreboard, per-question accuracy, results.json.
- `system_eval_*/`: whole-system results, fusion models, test predictions.
- `yolo/`: thresholds, pool tables, error analysis, optional fold weights.
- `laya_config/`: trainer_state.json, rl_agent_config.json, card_questions.json, cards_table.csv, model card.
- `gpt_test_sample_*.zip`: the GPT test sample (if G1 was run).
- `environment.json`: library versions.