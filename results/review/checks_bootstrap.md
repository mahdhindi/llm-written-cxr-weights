# Paired bootstraps (2000 resamples of images)

| Comparison | Images | AUROC A | AUROC B | A - B [95% CI] | share of resamples with A - B <= 0 |
|---|---|---|---|---|---|
| H edit vs unedited fine-tuned ResNet-50 | 312 | 0.977 | 0.965 | +0.011 [+0.005, +0.019] | 0.000 |
| G LLM head vs selection rule (17 passes) | 618 | 0.902 | 0.883 | +0.019 [+0.006, +0.032] | 0.001 |
