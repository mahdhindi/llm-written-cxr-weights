# Condition E_api_r2: LLM edit of the trained ResNet-50's final layer (scoring half of the official test folder (patients not in the practice half), n = 312; size-matched pairs within it: 72 images)

| Model | How | Test AUROC [95% CI] | Accuracy | Sensitivity | Specificity | Balanced acc. | Size-matched AUROC |
|---|---|---|---|---|---|---|---|
| ResNet-50, trained (unedited) | gradient descent, A1 protocol, seed 42 | 0.965 [0.942, 0.983] | 0.763 | 0.995 | 0.354 | 0.674 | 0.910 |
| ResNet-50 + threshold moved on practice set | rival: one number changed (threshold 0.999, Youden on the 306 practice images) | 0.965 [0.942, 0.983] | 0.904 | 0.920 | 0.876 | 0.898 | 0.910 |
| ResNet-50 edited by Astra-API | no gradients; 2048 of 2,048 weights changed, bias +0.018 -> -6.890 | 0.966 [0.943, 0.984] | 0.913 | 0.920 | 0.903 | 0.911 | 0.907 |
