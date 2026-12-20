# Paired bootstraps on RSNA (n = 14863; 2000 resamples, seed 0). Runs of one condition are averaged within each resample.

| Comparison | A | B | AUROC A | AUROC B | Difference [95% CI] | Share of resamples with difference <= 0 |
|---|---|---|---|---|---|---|
| A vs data-matched CNN | Claude Fable 5.2 A (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.756 | 0.699 | +0.057 [+0.047, +0.068] | 0.000 |
| A vs fully trained CNN | Claude Fable 5.2 A (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.756 | 0.768 | -0.012 [-0.020, -0.003] | 0.997 |
| A vs edge filters + rule | Claude Fable 5.2 A (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.756 | 0.674 | +0.082 [+0.074, +0.091] | 0.000 |
| C vs data-matched CNN | Claude Fable 5.2 C (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.726 | 0.699 | +0.028 [+0.017, +0.040] | 0.000 |
| C vs fully trained CNN | Claude Fable 5.2 C (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.726 | 0.768 | -0.041 [-0.051, -0.031] | 1.000 |
| C vs edge filters + rule | Claude Fable 5.2 C (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.726 | 0.674 | +0.053 [+0.045, +0.061] | 0.000 |
| B vs data-matched CNN | Claude Fable 5.2 B (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.741 | 0.699 | +0.043 [+0.031, +0.054] | 0.000 |
| B vs fully trained CNN | Claude Fable 5.2 B (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.741 | 0.768 | -0.026 [-0.035, -0.017] | 1.000 |
| B vs edge filters + rule | Claude Fable 5.2 B (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.741 | 0.674 | +0.068 [+0.063, +0.073] | 0.000 |
| D vs data-matched CNN | Claude Fable 5.2 D (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.774 | 0.699 | +0.075 [+0.065, +0.086] | 0.000 |
| D vs fully trained CNN | Claude Fable 5.2 D (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.774 | 0.768 | +0.006 [-0.002, +0.015] | 0.085 |
| D vs edge filters + rule | Claude Fable 5.2 D (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.774 | 0.674 | +0.100 [+0.094, +0.107] | 0.000 |
| F vs data-matched CNN | Claude Fable 5.2 F (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.776 | 0.699 | +0.078 [+0.067, +0.088] | 0.000 |
| F vs fully trained CNN | Claude Fable 5.2 F (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.776 | 0.768 | +0.009 [+0.002, +0.016] | 0.009 |
| F vs edge filters + rule | Claude Fable 5.2 F (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.776 | 0.674 | +0.103 [+0.097, +0.108] | 0.000 |
| G vs selection rule | Claude Fable 5.2 G (mean of 3) | selection rule on ResNet-50 features (no gradients) G-rule (mean of 1) | 0.721 | 0.723 | -0.003 [-0.008, +0.003] | 0.815 |
| G vs probe (782) | Claude Fable 5.2 G (mean of 3) | linear probe, 782 practice images G-probe782 (mean of 1) | 0.721 | 0.821 | -0.100 [-0.107, -0.094] | 1.000 |
| G vs probe (4,424) | Claude Fable 5.2 G (mean of 3) | linear probe, 4,424 training images G-probe4424 (mean of 1) | 0.721 | 0.834 | -0.113 [-0.120, -0.106] | 1.000 |
| E vs unedited | Claude Fable 5.2 E (mean of 3) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.944 | 0.944 | +0.000 [-0.000, +0.000] | 0.537 |
| E vs re-trained layer | Claude Fable 5.2 E (mean of 3) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.944 | 0.944 | +0.000 [-0.001, +0.001] | 0.439 |
| H vs unedited | Claude Fable 5.2 H (mean of 3) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.937 | 0.944 | -0.006 [-0.008, -0.005] | 1.000 |
| H vs re-trained layer | Claude Fable 5.2 H (mean of 3) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.937 | 0.944 | -0.006 [-0.008, -0.004] | 1.000 |
| F vs data-matched CNN | Claude Fable 5.2 (chat) F (mean of 1) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.732 | 0.699 | +0.034 [+0.022, +0.045] | 0.000 |
| F vs fully trained CNN | Claude Fable 5.2 (chat) F (mean of 1) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.732 | 0.768 | -0.035 [-0.045, -0.026] | 1.000 |
| F vs edge filters + rule | Claude Fable 5.2 (chat) F (mean of 1) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.732 | 0.674 | +0.059 [+0.054, +0.063] | 0.000 |
| A vs data-matched CNN | GPT-6 (chat) A (mean of 1) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.520 | 0.699 | -0.179 [-0.194, -0.165] | 1.000 |
| A vs fully trained CNN | GPT-6 (chat) A (mean of 1) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.520 | 0.768 | -0.248 [-0.260, -0.236] | 1.000 |
| A vs edge filters + rule | GPT-6 (chat) A (mean of 1) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.520 | 0.674 | -0.154 [-0.166, -0.142] | 1.000 |
| C vs data-matched CNN | GPT-6 (chat) C (mean of 1) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.637 | 0.699 | -0.062 [-0.075, -0.049] | 1.000 |
| C vs fully trained CNN | GPT-6 (chat) C (mean of 1) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.637 | 0.768 | -0.131 [-0.142, -0.120] | 1.000 |
| C vs edge filters + rule | GPT-6 (chat) C (mean of 1) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.637 | 0.674 | -0.037 [-0.048, -0.026] | 1.000 |
| B vs data-matched CNN | GPT-6 (chat) B (mean of 1) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.712 | 0.699 | +0.014 [+0.002, +0.026] | 0.012 |
| B vs fully trained CNN | GPT-6 (chat) B (mean of 1) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.712 | 0.768 | -0.055 [-0.063, -0.047] | 1.000 |
| B vs edge filters + rule | GPT-6 (chat) B (mean of 1) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.712 | 0.674 | +0.039 [+0.028, +0.049] | 0.000 |
| D vs data-matched CNN | GPT-6 (chat) D (mean of 1) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.723 | 0.699 | +0.024 [+0.012, +0.036] | 0.000 |
| D vs fully trained CNN | GPT-6 (chat) D (mean of 1) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.723 | 0.768 | -0.045 [-0.053, -0.036] | 1.000 |
| D vs edge filters + rule | GPT-6 (chat) D (mean of 1) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.723 | 0.674 | +0.049 [+0.039, +0.059] | 0.000 |
| F vs data-matched CNN | GPT-6 (chat) F (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.718 | 0.699 | +0.020 [+0.009, +0.031] | 0.000 |
| F vs fully trained CNN | GPT-6 (chat) F (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.718 | 0.768 | -0.049 [-0.059, -0.039] | 1.000 |
| F vs edge filters + rule | GPT-6 (chat) F (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.718 | 0.674 | +0.045 [+0.040, +0.050] | 0.000 |
| G vs selection rule | GPT-6 (chat) G (mean of 1) | selection rule on ResNet-50 features (no gradients) G-rule (mean of 1) | 0.757 | 0.723 | +0.034 [+0.028, +0.040] | 0.000 |
| G vs probe (782) | GPT-6 (chat) G (mean of 1) | linear probe, 782 practice images G-probe782 (mean of 1) | 0.757 | 0.821 | -0.064 [-0.071, -0.057] | 1.000 |
| G vs probe (4,424) | GPT-6 (chat) G (mean of 1) | linear probe, 4,424 training images G-probe4424 (mean of 1) | 0.757 | 0.834 | -0.077 [-0.085, -0.070] | 1.000 |
| E vs unedited | GPT-6 (chat) E (mean of 1) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.944 | 0.944 | -0.000 [-0.001, -0.000] | 1.000 |
| E vs re-trained layer | GPT-6 (chat) E (mean of 1) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.944 | 0.944 | -0.000 [-0.002, +0.001] | 0.676 |
| H vs unedited | GPT-6 (chat) H (mean of 1) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.942 | 0.944 | -0.002 [-0.003, -0.001] | 1.000 |
| H vs re-trained layer | GPT-6 (chat) H (mean of 1) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.942 | 0.944 | -0.002 [-0.003, -0.001] | 1.000 |
| A vs data-matched CNN | GPT-6.2 A (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.690 | 0.699 | -0.009 [-0.021, +0.004] | 0.912 |
| A vs fully trained CNN | GPT-6.2 A (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.690 | 0.768 | -0.078 [-0.087, -0.068] | 1.000 |
| A vs edge filters + rule | GPT-6.2 A (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.690 | 0.674 | +0.016 [+0.006, +0.026] | 0.001 |
| C vs data-matched CNN | GPT-6.2 C (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.680 | 0.699 | -0.019 [-0.031, -0.006] | 0.996 |
| C vs fully trained CNN | GPT-6.2 C (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.680 | 0.768 | -0.088 [-0.097, -0.077] | 1.000 |
| C vs edge filters + rule | GPT-6.2 C (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.680 | 0.674 | +0.006 [-0.002, +0.014] | 0.056 |
| B vs data-matched CNN | GPT-6.2 B (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.792 | 0.699 | +0.093 [+0.083, +0.104] | 0.000 |
| B vs fully trained CNN | GPT-6.2 B (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.792 | 0.768 | +0.024 [+0.016, +0.033] | 0.000 |
| B vs edge filters + rule | GPT-6.2 B (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.792 | 0.674 | +0.118 [+0.111, +0.125] | 0.000 |
| D vs data-matched CNN | GPT-6.2 D (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.779 | 0.699 | +0.081 [+0.070, +0.091] | 0.000 |
| D vs fully trained CNN | GPT-6.2 D (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.779 | 0.768 | +0.012 [+0.003, +0.020] | 0.002 |
| D vs edge filters + rule | GPT-6.2 D (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.779 | 0.674 | +0.106 [+0.098, +0.113] | 0.000 |
| F vs data-matched CNN | GPT-6.2 F (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.735 | 0.699 | +0.036 [+0.025, +0.047] | 0.000 |
| F vs fully trained CNN | GPT-6.2 F (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.735 | 0.768 | -0.033 [-0.041, -0.024] | 1.000 |
| F vs edge filters + rule | GPT-6.2 F (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.735 | 0.674 | +0.061 [+0.056, +0.067] | 0.000 |
| G vs selection rule | GPT-6.2 G (mean of 3) | selection rule on ResNet-50 features (no gradients) G-rule (mean of 1) | 0.740 | 0.723 | +0.017 [+0.012, +0.021] | 0.000 |
| G vs probe (782) | GPT-6.2 G (mean of 3) | linear probe, 782 practice images G-probe782 (mean of 1) | 0.740 | 0.821 | -0.081 [-0.087, -0.075] | 1.000 |
| G vs probe (4,424) | GPT-6.2 G (mean of 3) | linear probe, 4,424 training images G-probe4424 (mean of 1) | 0.740 | 0.834 | -0.094 [-0.101, -0.087] | 1.000 |
| E vs unedited | GPT-6.2 E (mean of 3) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.941 | 0.944 | -0.003 [-0.005, -0.002] | 1.000 |
| E vs re-trained layer | GPT-6.2 E (mean of 3) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.941 | 0.944 | -0.003 [-0.005, -0.002] | 1.000 |
| H vs unedited | GPT-6.2 H (mean of 3) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.945 | 0.944 | +0.001 [-0.000, +0.001] | 0.025 |
| H vs re-trained layer | GPT-6.2 H (mean of 3) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.945 | 0.944 | +0.001 [-0.000, +0.002] | 0.084 |
| A vs data-matched CNN | Kimi K3.1 Pro A (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.516 | 0.699 | -0.182 [-0.197, -0.168] | 1.000 |
| A vs fully trained CNN | Kimi K3.1 Pro A (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.516 | 0.768 | -0.251 [-0.263, -0.240] | 1.000 |
| A vs edge filters + rule | Kimi K3.1 Pro A (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.516 | 0.674 | -0.157 [-0.169, -0.145] | 1.000 |
| C vs data-matched CNN | Kimi K3.1 Pro C (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.489 | 0.699 | -0.209 [-0.223, -0.195] | 1.000 |
| C vs fully trained CNN | Kimi K3.1 Pro C (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.489 | 0.768 | -0.278 [-0.289, -0.267] | 1.000 |
| C vs edge filters + rule | Kimi K3.1 Pro C (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.489 | 0.674 | -0.184 [-0.196, -0.173] | 1.000 |
| B vs data-matched CNN | Kimi K3.1 Pro B (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.700 | 0.699 | +0.001 [-0.011, +0.012] | 0.428 |
| B vs fully trained CNN | Kimi K3.1 Pro B (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.700 | 0.768 | -0.068 [-0.077, -0.058] | 1.000 |
| B vs edge filters + rule | Kimi K3.1 Pro B (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.700 | 0.674 | +0.026 [+0.022, +0.030] | 0.000 |
| D vs data-matched CNN | Kimi K3.1 Pro D (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.685 | 0.699 | -0.014 [-0.025, -0.003] | 0.992 |
| D vs fully trained CNN | Kimi K3.1 Pro D (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.685 | 0.768 | -0.083 [-0.091, -0.074] | 1.000 |
| D vs edge filters + rule | Kimi K3.1 Pro D (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.685 | 0.674 | +0.011 [+0.005, +0.017] | 0.000 |
| F vs data-matched CNN | Kimi K3.1 Pro F (mean of 3) | same CNN, gradient-trained on the 782 practice images CNN-782 (mean of 2) | 0.682 | 0.699 | -0.016 [-0.028, -0.005] | 0.999 |
| F vs fully trained CNN | Kimi K3.1 Pro F (mean of 3) | same CNN, gradient-trained on 4,424 images CNN-4424 (mean of 2) | 0.682 | 0.768 | -0.085 [-0.095, -0.075] | 1.000 |
| F vs edge filters + rule | Kimi K3.1 Pro F (mean of 3) | edge filter bank + selection rule (no gradients) edge-rule (mean of 1) | 0.682 | 0.674 | +0.009 [+0.004, +0.014] | 0.000 |
| G vs selection rule | Kimi K3.1 Pro G (mean of 3) | selection rule on ResNet-50 features (no gradients) G-rule (mean of 1) | 0.740 | 0.723 | +0.016 [+0.010, +0.022] | 0.000 |
| G vs probe (782) | Kimi K3.1 Pro G (mean of 3) | linear probe, 782 practice images G-probe782 (mean of 1) | 0.740 | 0.821 | -0.081 [-0.087, -0.075] | 1.000 |
| G vs probe (4,424) | Kimi K3.1 Pro G (mean of 3) | linear probe, 4,424 training images G-probe4424 (mean of 1) | 0.740 | 0.834 | -0.094 [-0.101, -0.088] | 1.000 |
| E vs unedited | Kimi K3.1 Pro E (mean of 3) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.944 | 0.944 | +0.000 [-0.000, +0.000] | 0.084 |
| E vs re-trained layer | Kimi K3.1 Pro E (mean of 3) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.944 | 0.944 | +0.000 [-0.001, +0.001] | 0.398 |
| H vs unedited | Kimi K3.1 Pro H (mean of 3) | fine-tuned ResNet-50, unedited unedited (mean of 1) | 0.942 | 0.944 | -0.002 [-0.003, -0.001] | 1.000 |
| H vs re-trained layer | Kimi K3.1 Pro H (mean of 3) | last layer re-trained on the 306 practice images retrained-layer (mean of 1) | 0.942 | 0.944 | -0.002 [-0.003, -0.001] | 0.999 |
