# Condition R: readout on the fixed filter bank (official test folder, n = 618)

| Readout on 16 fixed filters | How | Test AUROC [95% CI] | Sens. | Spec. |
|---|---|---|---|---|
| Readout written by kimi31-API | no training; 20 practice passes + filter report | 0.847 [0.814, 0.877] | 0.948 | 0.476 |
| Selection rule (mechanical rival) | top-64 of 256 features by separation on the 782 practice images; no gradients | 0.893 [0.865, 0.918] | 0.000 | 1.000 |
| Logistic regression (trained) | on the 782 practice images, C=1.0 by 5-fold CV | 0.927 [0.907, 0.946] | 0.992 | 0.420 |
