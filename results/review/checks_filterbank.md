# Non-LLM rivals for F: fixed filter bank + readout (resize=pad; test n=618)

| Fixed filter bank | Readout | Practice AUROC | Test AUROC [95% CI] |
|---|---|---|---|
| Sobel/Gabor bank | selection rule (top-64 of 256, no gradients) | 0.962 | 0.893 [0.865, 0.918] |
| Sobel/Gabor bank | logistic regression on 782 practice images (C=10.0, 5-fold CV) | 0.992 | 0.913 [0.890, 0.935] |
| random bank (seed 0) | selection rule (top-4 of 256, no gradients) | 0.945 | 0.800 [0.762, 0.834] |
| random bank (seed 0) | logistic regression on 782 practice images (C=1.0, 5-fold CV) | 0.991 | 0.892 [0.863, 0.919] |
| random bank (seed 1) | selection rule (top-256 of 256, no gradients) | 0.925 | 0.788 [0.748, 0.823] |
| random bank (seed 1) | logistic regression on 782 practice images (C=1.0, 5-fold CV) | 0.995 | 0.907 [0.879, 0.934] |
| random bank (seed 2) | selection rule (top-4 of 256, no gradients) | 0.929 | 0.776 [0.734, 0.811] |
| random bank (seed 2) | logistic regression on 782 practice images (C=0.01, 5-fold CV) | 0.987 | 0.899 [0.871, 0.926] |
