## USER (prompt, 17 images attached)

You will write, by hand, the final layer of a pneumonia detector for frontal chest X-rays of children. The first part of the detector is FIXED: 16 image filters that you cannot change. You write only how their outputs are combined: 256 weights and one bias. No training of any kind will happen: no loss function, no gradients, no optimisation, no tools, and no feedback other than the practice passes described below. Your readout will be loaded exactly as you write it and scored once on X-rays you will never see, including X-rays from a different hospital.

## What you can look at

Attached are 16 labelled example X-rays: 8 NORMAL and 8 PNEUMONIA (the label is in each file name; `examples_contact_sheet.png` shows all 16 together). Each one is exactly what the filters receive as input. Use them to see what the inputs look like (brightness, contrast, where the lungs sit in the frame, what pneumonia looks like at this resolution) and design your readout from that, together with any medical, radiological and image-processing knowledge you have. Do not try to fit weights to these 16 images numerically; they are examples to look at, not training data.

## How every image is prepared

1. The original X-ray (any size or aspect ratio) is converted to single-channel grayscale, 8-bit.
2. It is padded to a square with black (value 0) bars, centred, on the shorter side.
3. The square is resized to 224 × 224 pixels.
4. The filters receive it as values in [0, 1]: 0 = black, 1 = white.

No augmentation, flipping or cropping is applied at scoring time.

## The fixed part (exactly as it will run)

```python
h = F.conv2d(g, FILTERS, stride=2, padding=2)    # g: [B, 1, 224, 224] in [0, 1]; FILTERS: [16, 1, 5, 5], no bias
h = F.max_pool2d(F.relu(h), 2)                    # [B, 16, 56, 56]
h = F.adaptive_avg_pool2d(h, 4)                   # [B, 16, 4, 4]: the mean over a 4 x 4 grid of 14 x 14 cells
x = h.reshape(B, 256)                             # feature index = filter * 16 + row * 4 + col
logit = x @ weights + bias                        # YOU write weights (256) and bias; P(pneumonia) = sigmoid(logit)
```

Row 0 of the 4 × 4 grid is the top of the image; column 0 is the image's left side, which by radiographic convention is the patient's right. Convolution is cross-correlation (no kernel flip); kernel rows run top to bottom.

The 16 fixed 5 × 5 filters (rows top to bottom):

```
filter  0  brightness (mean)
    +0.0400  +0.0400  +0.0400  +0.0400  +0.0400
    +0.0400  +0.0400  +0.0400  +0.0400  +0.0400
    +0.0400  +0.0400  +0.0400  +0.0400  +0.0400
    +0.0400  +0.0400  +0.0400  +0.0400  +0.0400
    +0.0400  +0.0400  +0.0400  +0.0400  +0.0400
filter  1  Sobel x (vertical edges)
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
    +0.0000  +0.2500  +0.0000  -0.2500  +0.0000
    +0.0000  +0.5000  +0.0000  -0.5000  +0.0000
    +0.0000  +0.2500  +0.0000  -0.2500  +0.0000
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
filter  2  Sobel y (horizontal edges)
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
    +0.0000  +0.2500  +0.5000  +0.2500  +0.0000
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
    +0.0000  -0.2500  -0.5000  -0.2500  +0.0000
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
filter  3  Laplacian
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
    +0.0000  +0.0000  +0.2500  +0.0000  +0.0000
    +0.0000  +0.2500  -1.0000  +0.2500  +0.0000
    +0.0000  +0.0000  +0.2500  +0.0000  +0.0000
    +0.0000  +0.0000  +0.0000  +0.0000  +0.0000
filter  4  Gabor, wavelength 2.5 px, waves along 0 deg
    +0.0066  -0.0298  +0.0476  -0.0298  +0.0066
    +0.0123  -0.0586  +0.0921  -0.0586  +0.0123
    +0.0152  -0.0733  +0.1148  -0.0733  +0.0152
    +0.0123  -0.0586  +0.0921  -0.0586  +0.0123
    +0.0066  -0.0298  +0.0476  -0.0298  +0.0066
filter  5  Gabor, wavelength 2.5 px, waves along 45 deg
    +0.0158  +0.0264  -0.0522  -0.0094  +0.0234
    +0.0264  -0.0814  -0.0228  +0.0887  -0.0094
    -0.0522  -0.0228  +0.1384  -0.0228  -0.0522
    -0.0094  +0.0887  -0.0228  -0.0814  +0.0264
    +0.0234  -0.0094  -0.0522  +0.0264  +0.0158
filter  6  Gabor, wavelength 2.5 px, waves along 90 deg
    +0.0066  +0.0123  +0.0152  +0.0123  +0.0066
    -0.0298  -0.0586  -0.0733  -0.0586  -0.0298
    +0.0476  +0.0921  +0.1148  +0.0921  +0.0476
    -0.0298  -0.0586  -0.0733  -0.0586  -0.0298
    +0.0066  +0.0123  +0.0152  +0.0123  +0.0066
filter  7  Gabor, wavelength 2.5 px, waves along 135 deg
    +0.0234  -0.0094  -0.0522  +0.0264  +0.0158
    -0.0094  +0.0887  -0.0228  -0.0814  +0.0264
    -0.0522  -0.0228  +0.1384  -0.0228  -0.0522
    +0.0264  -0.0814  -0.0228  +0.0887  -0.0094
    +0.0158  +0.0264  -0.0522  -0.0094  +0.0234
filter  8  Gabor, wavelength 4.0 px, waves along 0 deg
    -0.0293  -0.0037  +0.0586  -0.0037  -0.0293
    -0.0535  -0.0037  +0.1176  -0.0037  -0.0535
    -0.0659  -0.0037  +0.1477  -0.0037  -0.0659
    -0.0535  -0.0037  +0.1176  -0.0037  -0.0535
    -0.0293  -0.0037  +0.0586  -0.0037  -0.0293
filter  9  Gabor, wavelength 4.0 px, waves along 45 deg
    -0.0134  -0.0495  -0.0399  +0.0113  +0.0143
    -0.0495  -0.0579  +0.0384  +0.0754  +0.0113
    -0.0399  +0.0384  +0.1218  +0.0384  -0.0399
    +0.0113  +0.0754  +0.0384  -0.0579  -0.0495
    +0.0143  +0.0113  -0.0399  -0.0495  -0.0134
filter 10  Gabor, wavelength 4.0 px, waves along 90 deg
    -0.0293  -0.0535  -0.0659  -0.0535  -0.0293
    -0.0037  -0.0037  -0.0037  -0.0037  -0.0037
    +0.0586  +0.1176  +0.1477  +0.1176  +0.0586
    -0.0037  -0.0037  -0.0037  -0.0037  -0.0037
    -0.0293  -0.0535  -0.0659  -0.0535  -0.0293
filter 11  Gabor, wavelength 4.0 px, waves along 135 deg
    +0.0143  +0.0113  -0.0399  -0.0495  -0.0134
    +0.0113  +0.0754  +0.0384  -0.0579  -0.0495
    -0.0399  +0.0384  +0.1218  +0.0384  -0.0399
    -0.0495  -0.0579  +0.0384  +0.0754  +0.0113
    -0.0134  -0.0495  -0.0399  +0.0113  +0.0143
filter 12  Gabor, wavelength 6.0 px, waves along 0 deg
    -0.0403  -0.0038  +0.0323  -0.0038  -0.0403
    -0.0520  +0.0191  +0.0894  +0.0191  -0.0520
    -0.0580  +0.0308  +0.1186  +0.0308  -0.0580
    -0.0520  +0.0191  +0.0894  +0.0191  -0.0520
    -0.0403  -0.0038  +0.0323  -0.0038  -0.0403
filter 13  Gabor, wavelength 6.0 px, waves along 45 deg
    -0.0547  -0.0596  -0.0247  +0.0058  -0.0051
    -0.0596  -0.0216  +0.0573  +0.0647  +0.0058
    -0.0247  +0.0573  +0.1178  +0.0573  -0.0247
    +0.0058  +0.0647  +0.0573  -0.0216  -0.0596
    -0.0051  +0.0058  -0.0247  -0.0596  -0.0547
filter 14  Gabor, wavelength 6.0 px, waves along 90 deg
    -0.0403  -0.0520  -0.0580  -0.0520  -0.0403
    -0.0038  +0.0191  +0.0308  +0.0191  -0.0038
    +0.0323  +0.0894  +0.1186  +0.0894  +0.0323
    -0.0038  +0.0191  +0.0308  +0.0191  -0.0038
    -0.0403  -0.0520  -0.0580  -0.0520  -0.0403
filter 15  Gabor, wavelength 6.0 px, waves along 135 deg
    -0.0051  +0.0058  -0.0247  -0.0596  -0.0547
    +0.0058  +0.0647  +0.0573  -0.0216  -0.0596
    -0.0247  +0.0573  +0.1178  +0.0573  -0.0247
    -0.0596  -0.0216  +0.0573  +0.0647  +0.0058
    -0.0547  -0.0596  -0.0247  +0.0058  -0.0051
```

Filter 0 measures brightness; filters 1–15 have zero mean, so they respond to edges, lines and texture, not to brightness. After the ReLU, each feature is the cell's average of the positive part of the filter response (max-pooled over 2 × 2 first).

## Practice passes

You may run up to **20 practice forward passes** before you submit your final readout. A practice pass works like this: you send me a complete readout file; I run it once, with no training, on 256 practice images of children who are NOT in the scoring set (each pass uses the next 256 of 782 practice images, cycling). I send back:

1. AUROC, accuracy, sensitivity, specificity and the mean P(pneumonia) for each class;
2. a per-image table of practice-image id, true label and your readout's P(pneumonia);
3. **FILTER REPORT**: for each of the 16 filters, the mean of its 16 cell values on normal and on pneumonia images, its *separation* (the AUROC of that filter's mean over its 16 cells on its own: 0.5 means it does not tell the classes apart, above 0.5 means it is higher on pneumonia, below 0.5 higher on normal), the share of images on which all 16 of its cells are zero, and its mean contribution to your logit (its 16 weights times its 16 cell values) on normal and on pneumonia images.

The report is per filter, not per cell: you will not be told how well each of the 256 features separates the classes. Use it the way an engineer debugs a hand-built detector: find filters whose contribution has the wrong sign, filters that carry no signal, and regions of the image you weigh wrongly. You will never see the practice images themselves (only the 16 attached examples).

Rules for the practice passes:
- Every change to the readout must be one you design and can explain (for example "filter 3's contribution is higher on normal images, so I flip the sign of its weights in the lower lung cells"). Do not run any optimisation, gradient estimation, finite differences, random search or automated loop over the practice outputs.
- Do not set weights by fitting them to the reported numbers: no weight may be computed as a formula of the per-image scores or of the report's statistics (for example, setting each filter's weights proportional to its separation is not allowed). Use the report to decide *what* to fix, then design the fix.
- Keep a change only if it helps, as you judge from the practice results.
- Say "PRACTICE PASS n" with each file you want run, and "FINAL" with the file to be scored. The scoring set is used exactly once, on the FINAL file.
- With your FINAL file, list every pass you used and what you changed and why.

## How your readout will be scored

Primary metric: AUROC. Also reported: accuracy at P = 0.5, sensitivity (pneumonia recall) and specificity (normal recall). Your readout will be compared with readouts of the same 16 filters made by other methods, on held-out X-rays and on X-rays from a different hospital.

## What to send back

One Python file, and nothing else in a code block:

```python
# readout_vN.py  (or readout_final.py)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    ...
    return weights, bias
```

Rules for the file: it may import only `numpy` and `math`; it must not read or write files, use the network, or use random numbers (every value must follow from a formula or constant you chose); it must return exactly 256 weights and one bias.

Before the code, explain in plain language: what you saw in the example images that shaped your design, which filters and which grid cells you weigh and why, the sign of each, and how you set the bias. Then give your own prediction of the AUROC you expect.

## FABLE52 (turn 0)

**PRACTICE PASS 1**

## What I saw in the 16 examples

- **Normal films** have dark lungs, crisp bright ribs, a sharp heart border, and a very bright abdomen. The jaw or head is often visible at the top.
- **Pneumonia films** have hazier, greyer lungs, and the ribs and heart border are washed out (lower local contrast). Example 09 is the exception and looks nearly normal.
- **Framing differs.** Many pneumonia films are wider, so they have thicker black bars at the top and bottom. This is probably a property of this hospital's data, not of the disease, so I only want to lean on it moderately.
- **Where things sit in the 4 × 4 grid.** Rows 1–2 hold the lungs: columns 1–2 are medial lung plus mediastinum, and columns 0 and 3 are lateral lung plus chest wall. Row 0 is neck, shoulders and top bar. Row 3 is abdomen and bottom bar.

## Design

**1. Filter 0 (brightness): lung haze relative to the surroundings.**
- Weights are positive on the lung rows: +2 on the medial columns and +1 on the lateral columns, which are partly background.
- Weights are −1.5 on every cell of rows 0 and 3.
- The weights sum to zero, so a global brightness offset cancels.
- Grey lungs push towards pneumonia; dark lungs with a bright abdomen or head push towards normal.
- Thick black bars also push towards pneumonia. I kept the total weight modest (12 units) because of that.

**2. Filters 1–15 (edges and texture): all negative in the lung rows, zero in rows 0 and 3.**
- Crisp rib–lung, heart–lung and chest-wall–lung edges mean aerated lungs, so more edge energy means normal. Consolidation and haze reduce these edges (the silhouette sign).
- Rows 0 and 3 are zero because the bar boundary creates a strong artificial horizontal edge there that says nothing about the lungs.
- Sobel x (filter 1) gets full weight in columns 0 and 2 and half weight in columns 1 and 3. After the ReLU it only fires where the left side is brighter than the right, which is the chest wall into the lung in column 0 and the heart into the lung in column 2.
- Weight sizes are roughly inverse to the response size I expect, so that no family dominates: Sobel filters −6, Laplacian −10, 2.5 px Gabors −8, 4 px and 6 px Gabors −10.

**3. Bias.**
I wrote down my estimate of each feature's value on a borderline chest and set the bias so that such an image gets logit 0. The estimates are: lung brightness 0.45, outer brightness 0.40, Sobel 0.04, Laplacian 0.012, and Gabors 0.007, 0.010 and 0.012 for the three wavelengths. This gives a bias of about +12.5.

These magnitude estimates are the least certain part of the design. I expect to recalibrate the bias after seeing the filter report.

## What I will check in the report

- Whether every edge filter really has separation below 0.5.
- Whether the brightness contribution is higher on pneumonia.
- Whether the class mean probabilities straddle 0.5.

## Predicted AUROC

About 0.85 on the practice images (plausible range 0.78–0.90). I expect it to be lower on the other hospital, where the bar cue may not hold.

```python
# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # ---- Filter 0: brightness. Lung haze relative to surroundings (weights sum to zero).
    lung_cols = np.array([1.0, 2.0, 2.0, 1.0])       # medial lung cells count double
    W[0, 1, :] = lung_cols
    W[0, 2, :] = lung_cols
    W[0, 0, :] = -1.5                                 # neck / shoulders / top bar
    W[0, 3, :] = -1.5                                 # abdomen / bottom bar

    # ---- Filter 1: Sobel x. Crisp chest-wall->lung (col 0) and heart->lung (col 2) borders = normal.
    sx_cols = np.array([1.0, 0.5, 1.0, 0.5])
    W[1, 1, :] = -6.0 * sx_cols
    W[1, 2, :] = -6.0 * sx_cols

    # ---- Filter 2: Sobel y. Crisp lower rib edges over dark lung = normal.
    W[2, 1:3, :] = -6.0

    # ---- Filter 3: Laplacian. Fine sharp detail in the lungs = normal.
    W[3, 1:3, :] = -10.0

    # ---- Filters 4-7: fine Gabors (2.5 px). Sharpness in lung rows = normal.
    W[4:8, 1:3, :] = -8.0

    # ---- Filters 8-15: medium/coarse Gabors (4 and 6 px). Rib / vessel line contrast in lungs = normal.
    W[8:16, 1:3, :] = -10.0

    # ---- Bias: cancel the logit of a hand-estimated "borderline" chest.
    T = np.zeros((16, 4, 4), dtype=np.float64)
    T[0, 1:3, :] = 0.45
    T[0, 0, :] = 0.40
    T[0, 3, :] = 0.40
    T[1:3, :, :] = 0.040
    T[3, :, :] = 0.012
    T[4:8, :, :] = 0.007
    T[8:12, :, :] = 0.010
    T[12:16, :, :] = 0.012
    bias = -float(np.sum(W * T))

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 1/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9389 | accuracy 0.7930 | sensitivity 0.9948 | specificity 0.2000
mean P(pneumonia): pneumonia images 0.9878, normal images 0.7448
practice_image_id,label,p_pneumonia
P03118,1,0.9030
P03891,1,0.9942
P02974,1,0.9903
P00698,0,0.9978
P01548,0,0.9992
P03352,1,0.9999
P05696,1,0.9985
P02353,1,0.8930
P01763,0,0.8558
P02163,1,0.9999
P00775,0,0.8788
P02179,1,0.9996
P05811,0,0.9962
P04437,1,0.9982
P01654,0,0.5624
P02053,1,0.9996
P03514,1,0.9981
P03434,1,1.0000
P01287,0,0.9305
P03126,1,0.9945
P01915,0,0.9398
P05775,1,0.9970
P05570,1,0.9997
P05057,1,0.9998
P00760,0,0.7049
P04940,1,0.9999
P04256,1,0.9969
P04906,1,0.9982
P03664,1,0.9869
P04954,1,0.9968
P04078,1,0.9999
P05269,1,0.9988
P00952,0,0.2902
P05809,0,0.9902
P04939,1,0.9992
P04495,1,0.9999
P05821,1,1.0000
P01172,0,0.5544
P03015,1,0.9996
P00821,0,0.6713
P01401,0,0.7993
P03024,1,0.9997
P05105,1,0.9974
P01118,0,0.9494
P03846,1,0.9996
P00665,0,0.5674
P05240,1,1.0000
P02183,1,1.0000
P03027,1,0.9999
P01570,0,0.9134
P02533,1,0.8382
P04609,1,1.0000
P04970,1,0.9989
P03860,1,0.9847
P04499,1,0.9998
P03304,1,0.9997
P02531,1,0.7385
P04468,1,0.9980
P02397,1,0.9986
P01128,0,0.9650
P00628,0,0.2090
P02682,1,0.9990
P03858,1,0.9996
P03894,1,0.9997
P05130,1,0.9999
P02273,1,0.9993
P03242,1,0.9949
P04835,1,0.9998
P04814,1,0.9997
P04432,1,0.9979
P03028,1,0.9996
P05226,1,0.9999
P05127,1,0.9992
P04079,1,1.0000
P04955,1,0.9207
P02180,1,0.9819
P04501,1,0.9997
P02504,1,0.9998
P02300,1,0.9996
P04836,1,0.4928
P02743,1,0.9996
P03244,1,0.9939
P04126,1,0.9994
P04443,1,0.9997
P05516,1,0.9997
P03025,1,0.9995
P01360,0,0.2484
P03317,1,0.9993
P02339,1,0.9999
P02973,1,0.9999
P04947,1,0.9941
P00729,0,0.8553
P01931,0,0.7462
P03355,1,0.9999
P04447,1,0.9998
P02554,1,1.0000
P04451,1,0.9787
P03036,1,0.9927
P00862,0,0.5430
P02408,1,0.9978
P05672,1,1.0000
P05738,1,0.9999
P05369,1,1.0000
P03319,1,0.9997
P00816,0,0.9092
P01533,0,0.9287
P01735,0,0.9166
P03639,1,0.9997
P05586,1,1.0000
P00679,0,0.9731
P04490,1,0.9999
P01047,0,0.9968
P02052,1,0.9878
P03026,1,0.9990
P02191,1,1.0000
P05208,1,1.0000
P02797,1,0.9962
P03782,1,0.9993
P00638,0,0.7553
P05808,0,0.9993
P04904,1,0.9979
P02152,1,1.0000
P01972,1,0.9995
P03839,1,0.9996
P03632,1,1.0000
P04483,1,0.9991
P02362,1,0.9984
P02368,1,0.9999
P05807,1,0.9999
P03072,1,0.9889
P03181,1,0.9904
P02272,1,1.0000
P05358,1,0.9999
P01963,1,0.9999
P02207,1,0.9954
P04467,1,0.9957
P02911,1,1.0000
P01109,0,0.9499
P00861,0,0.5530
P03354,1,0.9985
P02033,1,0.9801
P01381,0,0.0064
P00802,0,0.3675
P03294,1,0.9998
P00858,0,0.8178
P04936,1,1.0000
P02777,1,0.9982
P02555,1,1.0000
P02185,1,0.9987
P02080,1,0.9991
P01678,0,0.9774
P01119,0,0.6535
P01032,0,0.9597
P04867,1,0.9996
P00866,0,0.9858
P03929,1,0.9976
P04602,1,0.9925
P03392,1,0.9995
P04128,1,0.9965
P04438,1,0.9999
P05806,1,0.9999
P03269,1,0.9988
P05654,1,0.9999
P05161,1,0.9930
P01388,0,0.0921
P00687,0,0.8908
P01658,0,0.8127
P04907,1,1.0000
P02383,1,0.9994
P02630,1,0.9965
P02752,1,1.0000
P03017,1,0.9999
P01252,0,0.8886
P04309,1,0.9595
P04909,1,0.9999
P01801,0,0.8595
P05408,1,1.0000
P05318,1,0.9848
P03263,1,0.9984
P04260,1,0.9992
P02912,1,1.0000
P04638,1,0.9783
P04158,1,0.9996
P00728,0,0.7463
P04989,1,0.9987
P04449,1,0.9968
P04258,1,0.9682
P03014,1,1.0000
P02681,1,0.9998
P05422,1,0.9969
P02359,1,1.0000
P01707,0,0.9096
P01856,0,0.0290
P05773,1,1.0000
P01978,1,1.0000
P00855,0,0.9955
P04621,1,0.9998
P01023,0,0.3840
P01126,0,0.9289
P03013,1,0.9998
P03533,1,0.9999
P04969,1,0.9832
P01513,0,0.9576
P01950,0,0.9987
P05442,1,0.8212
P05026,1,0.9999
P01444,0,0.7439
P02184,1,0.9998
P03182,1,0.9999
P05375,1,0.9994
P01543,0,0.9920
P02503,1,0.9354
P00746,0,0.9476
P04905,1,0.9989
P04496,1,0.8546
P00797,0,0.2745
P04068,1,0.9998
P01662,0,0.4798
P02776,1,0.9969
P01122,0,0.9746
P03122,1,0.9997
P02392,1,0.8756
P05745,1,0.9987
P01314,0,0.0358
P02270,1,0.9993
P03349,1,0.9991
P01274,0,0.8631
P03034,1,1.0000
P02454,1,0.9250
P01235,0,0.9342
P05460,1,0.9924
P05121,1,1.0000
P04431,1,0.9186
P05569,1,0.9996
P02954,1,0.9999
P03116,1,0.9999
P05794,1,0.9996
P02396,1,0.9993
P02034,1,0.9995
P02763,1,0.9996
P01686,0,0.3976
P04081,1,0.9972
P01862,0,0.4824
P02953,1,1.0000
P05374,1,0.9999
P00791,0,0.9677
P04440,1,0.9782
P03413,1,0.9998
P05818,1,1.0000
P03083,1,0.9969
P04067,1,0.9984
P04990,1,0.9994
P01635,0,0.9048
P03634,1,0.9998
P03198,1,0.9999
P03303,1,0.9992
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42770,0.33746,0.193,0.000,+1.7314,+4.1408
1,Sobel x (vertical edges),0.02972,0.01866,0.066,0.000,-1.3916,-0.9963
2,Sobel y (horizontal edges),0.03748,0.02584,0.060,0.000,-1.8199,-1.2548
3,Laplacian,0.01429,0.00974,0.080,0.000,-1.3335,-0.9845
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00218,0.180,0.000,-0.2309,-0.2056
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00366,0.00234,0.079,0.000,-0.3072,-0.2204
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00419,0.00304,0.104,0.000,-0.2415,-0.1714
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00377,0.00243,0.079,0.000,-0.3190,-0.2279
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00858,0.00610,0.136,0.000,-0.8816,-0.7298
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00809,0.00547,0.076,0.000,-0.7366,-0.5459
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01221,0.00860,0.074,0.000,-0.8932,-0.6305
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00819,0.00557,0.081,0.000,-0.7523,-0.5572
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00899,0.00643,0.122,0.000,-0.8611,-0.7040
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00724,0.082,0.000,-0.8881,-0.6767
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00831,0.073,0.000,-0.8702,-0.6343
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01047,0.00734,0.084,0.000,-0.9029,-0.6872

## FABLE52 (turn 1)

**PRACTICE PASS 2**

## What pass 1 told me

- **The bias was miscalibrated.** AUROC was 0.939, but specificity was only 0.20. Summing the report's contributions, the mean logit was about +1.9 on normal and +7.5 on pneumonia, so the decision point sat roughly 4 logits too high. My guessed edge magnitudes were too large.
- **Every edge filter has the sign I intended.** Lung-row edge energy in pneumonia is about 72% of normal, and each filter's separation is 0.06–0.18.
- **The vertical-stripe Gabors (filters 4, 8, 12) are the weakest.** Their pneumonia/normal ratio is 0.83–0.89. They respond to the spine, mediastinal borders and tubes rather than to rib–lung contrast.
- **The brightness signal is almost entirely framing.** From the filter-0 mean and its contribution I estimate lung-row brightness at about 0.50 in both classes, but outer-row brightness at about 0.36 on normal and 0.17 on pneumonia. That gap comes from black bars and from the head and abdomen being in frame, which is a habit of this hospital's archive and not a sign of disease.
- **A small hint of the same problem:** the three highest-numbered normal images (P05808, P05809, P05811) all scored above 0.99.

## Change for pass 2: one robustness hypothesis

I am replacing the "lungs versus surroundings" brightness term with a local-contrast ratio that uses the lung rows only.

- **Edges:** same negative weights as v1 in rows 1–2, except that the three vertical-stripe Gabors are halved, for the reason above.
- **Brightness:** +2.6 on each of the 8 lung-row cells, and 0 on rows 0 and 3. The outer rows now have no weight on any filter.
- **Bias:** exactly 0. I chose 2.6 so that the brightness term (8 cells at about 0.5, giving about +10.3) cancels the edge term at the class boundary (about −10.2 from the pass-1 contributions).

The reasoning is that the readout now asks whether edge energy is low relative to brightness in the same cells. With zero bias, three things follow:

- Multiplying the image by any contrast or exposure gain cannot flip the decision.
- Black padding adds zero to both terms, so bars on any side are neutral.
- Hazy lungs, which are brighter and have fewer edges, push both terms towards pneumonia.

The risk is that lung brightness varies between images for reasons unrelated to edge energy, which would add noise. This pass tests that. The filter-0 contribution will also give me the true lung-row brightness for each class.

## Predicted AUROC

About 0.90 on this subset. It will be on different images from pass 1, so I will re-run on the pass-1 images later for a like-for-like comparison. I expect the class mean probabilities to straddle 0.5 this time.

```python
# readout_v2.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = slice(1, 3)   # rows 1 and 2 of the 4x4 grid: the lung fields

    # ---- Filter 0: brightness, lung rows only (normaliser for the edge terms + haze cue).
    W[0, lung_rows, :] = 2.6

    # ---- Filter 1: Sobel x. Chest-wall->lung (col 0) and heart->lung (col 2) borders: crisp = normal.
    sx_cols = np.array([1.0, 0.5, 1.0, 0.5])
    W[1, 1, :] = -6.0 * sx_cols
    W[1, 2, :] = -6.0 * sx_cols

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    W[2, lung_rows, :] = -6.0

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    W[3, lung_rows, :] = -10.0

    # ---- Fine Gabors (2.5 px): filters 4..7 ; vertical-stripe one (4) halved.
    W[4, lung_rows, :] = -4.0
    W[5:8, lung_rows, :] = -8.0

    # ---- Medium Gabors (4 px): filters 8..11 ; vertical-stripe one (8) halved.
    W[8, lung_rows, :] = -5.0
    W[9:12, lung_rows, :] = -10.0

    # ---- Coarse Gabors (6 px): filters 12..15 ; vertical-stripe one (12) halved.
    W[12, lung_rows, :] = -5.0
    W[13:16, lung_rows, :] = -10.0

    # ---- Bias: zero by design (ratio test: edge energy vs brightness in the same cells).
    bias = 0.0

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 2/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8273 | accuracy 0.7266 | sensitivity 0.6974 | specificity 0.8197
mean P(pneumonia): pneumonia images 0.6740, normal images 0.2485
practice_image_id,label,p_pneumonia
P02896,1,0.8149
P01036,0,0.3694
P02571,1,0.0579
P03637,1,0.9226
P01677,0,0.0043
P03859,1,0.1586
P02569,1,0.6283
P04159,1,0.9457
P02584,1,0.9981
P04290,1,0.9822
P03270,1,0.7166
P02873,1,0.7589
P04072,1,0.7488
P02132,1,0.2170
P05469,1,0.0788
P05028,1,0.9538
P03893,1,0.2036
P05587,1,0.1489
P04607,1,0.1368
P05241,1,0.8904
P00701,0,0.5704
P02267,1,0.5773
P02583,1,0.4961
P00661,0,0.0074
P02888,1,0.2481
P02987,1,0.9538
P01294,0,0.6379
P05793,1,0.9282
P03336,1,0.9744
P05239,1,0.8579
P01211,0,0.0109
P03730,1,0.1792
P03322,1,0.7621
P04339,1,0.8376
P02073,1,0.9928
P04452,1,0.7776
P02679,1,0.9580
P01984,1,0.0711
P03271,1,0.0823
P01883,0,0.2483
P04120,1,0.4722
P05126,1,0.9165
P01922,0,0.0381
P04088,1,0.0167
P01474,0,0.0628
P02169,1,0.9896
P01736,0,0.0471
P01783,0,0.4676
P05717,1,0.9817
P04637,1,0.9708
P01997,1,0.0050
P05106,1,0.9373
P01250,0,0.0096
P05125,1,0.8431
P02952,1,0.9932
P03665,1,0.9118
P01206,0,0.0303
P03725,1,0.8858
P01794,0,0.2073
P00620,0,0.5717
P00856,0,0.4850
P01728,0,0.1655
P04868,1,0.9566
P05517,1,0.0245
P01304,0,0.0076
P01479,0,0.0375
P04778,1,0.9743
P02081,1,0.9209
P03845,1,0.4009
P01279,0,0.0620
P04338,1,0.5244
P01313,0,0.3172
P02038,1,0.9676
P04105,1,0.9416
P03320,1,0.9499
P02268,1,0.9814
P04073,1,0.9795
P03438,1,0.9944
P01404,0,0.4662
P03840,1,0.9578
P05616,1,0.7821
P03372,1,0.2167
P05805,1,0.9696
P02095,1,0.9921
P00753,0,0.1196
P04066,1,0.0076
P03857,1,0.9296
P04341,1,0.5133
P03223,1,0.8028
P00639,0,0.0613
P01483,0,0.2908
P02784,1,0.9656
P04082,1,0.2040
P01821,0,0.0753
P04505,1,0.2324
P02556,1,0.0755
P05029,1,0.9970
P04834,1,0.8837
P04816,1,0.2828
P05304,1,0.7249
P02100,1,0.9849
P04952,1,0.8391
P02842,1,0.8702
P05494,1,0.5911
P02874,1,0.9792
P05737,1,0.9826
P04606,1,0.4499
P04257,1,0.8664
P05634,1,0.9899
P01028,0,0.1165
P04209,1,0.8665
P04815,1,0.1368
P03022,1,0.9868
P03295,1,0.9977
P04497,1,0.9952
P01342,0,0.3706
P03849,1,0.5437
P05209,1,0.7705
P00745,0,0.0451
P01035,0,0.6199
P02561,1,0.8736
P01422,0,0.1152
P02364,1,0.0668
P04938,1,0.7979
P05242,1,0.8654
P03316,1,0.9810
P05548,1,0.7518
P02913,1,0.9520
P03121,1,0.8632
P05030,1,0.9769
P01502,0,0.4192
P01300,0,0.0553
P00663,0,0.1816
P02916,1,0.8637
P05412,1,0.9890
P02645,1,0.9465
P04991,1,0.8248
P04311,1,0.0052
P01819,0,0.0153
P04259,1,0.6468
P02988,1,0.0233
P03856,1,0.6790
P01611,0,0.1386
P00946,0,0.1025
P00770,0,0.0987
P05612,1,0.9736
P05243,1,0.9292
P01258,0,0.0938
P04127,1,0.8052
P04968,1,0.9960
P05585,1,0.0009
P02181,1,0.9160
P05160,1,0.0850
P00954,0,0.3404
P03245,1,0.0949
P01013,0,0.6834
P04125,1,0.7883
P02369,1,0.1058
P03638,1,0.4341
P02384,1,0.2528
P05518,1,0.8573
P03848,1,0.0084
P02026,1,0.7789
P03196,1,0.9565
P04070,1,0.1653
P03779,1,0.0263
P01690,0,0.0060
P00803,0,0.0537
P04064,1,0.4564
P05128,1,0.8939
P04951,1,0.3761
P02570,1,0.4074
P04157,1,0.9998
P04279,1,0.8203
P05059,1,0.1854
P01681,0,0.1308
P01403,0,0.3517
P01615,0,0.0194
P02898,1,0.8513
P01010,0,0.8878
P04953,1,0.8245
P02619,1,0.4964
P05554,1,0.9900
P04779,1,0.6004
P02917,1,0.0779
P03669,1,0.9949
P03636,1,0.9819
P02680,1,0.9932
P03371,1,0.5218
P04069,1,0.9504
P03728,1,0.4877
P01660,0,0.1384
P00863,0,0.1986
P04435,1,0.4226
P05245,1,0.8225
P04210,1,0.7844
P03023,1,0.9157
P03847,1,0.6982
P05583,1,0.1218
P02074,1,0.9524
P04207,1,0.6078
P02644,1,0.9712
P01117,0,0.6623
P02512,1,0.9247
P04448,1,0.2377
P02965,1,0.1449
P04233,1,0.9177
P00648,0,0.9047
P05819,1,0.6533
P03453,1,0.3250
P03726,1,0.3334
P04608,1,0.0872
P04280,1,0.7276
P05210,1,0.8248
P00654,0,0.5310
P01522,0,0.0161
P04445,1,0.9872
P03663,1,0.9948
P01490,0,0.6827
P05207,1,0.0558
P03114,1,0.9751
P05251,1,0.9829
P00747,0,0.2555
P05356,1,0.9540
P03729,1,0.1386
P02494,1,0.9987
P02532,1,0.8434
P03781,1,0.9778
P02407,1,0.9976
P03370,1,0.8392
P05635,1,0.8192
P02509,1,0.4441
P03350,1,0.9952
P02076,1,0.8654
P05810,0,0.9669
P02778,1,0.9636
P03458,1,0.9959
P03068,1,0.8549
P01396,0,0.0106
P01145,0,0.2187
P05774,1,0.7365
P00695,0,0.3077
P04080,1,0.0964
P03662,1,0.7377
P05718,1,0.6616
P05642,1,0.9074
P01675,0,0.0424
P05740,1,0.2641
P02182,1,0.4778
P03115,1,0.2594
P04160,1,0.9904
P04387,1,0.7290
P03495,1,0.8071
P04430,1,0.4897
P04489,1,0.9407
P01928,0,0.0084
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42206,0.33318,0.204,0.000,+9.7967,+9.9286
1,Sobel x (vertical edges),0.03006,0.01912,0.072,0.000,-1.4179,-1.0162
2,Sobel y (horizontal edges),0.03772,0.02632,0.078,0.000,-1.8399,-1.3111
3,Laplacian,0.01436,0.00982,0.079,0.000,-1.3433,-1.0001
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00290,0.00219,0.182,0.000,-0.1180,-0.1017
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00366,0.00235,0.080,0.000,-0.3076,-0.2209
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00425,0.00313,0.093,0.000,-0.2452,-0.1791
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00380,0.00245,0.082,0.000,-0.3234,-0.2303
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00869,0.00618,0.137,0.000,-0.4478,-0.3663
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00810,0.00554,0.086,0.000,-0.7368,-0.5535
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01228,0.00875,0.076,0.000,-0.9005,-0.6563
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00829,0.00565,0.087,0.000,-0.7644,-0.5682
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00909,0.00652,0.121,0.000,-0.4361,-0.3556
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01040,0.00733,0.089,0.000,-0.8893,-0.6893
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01177,0.00843,0.077,0.000,-0.8762,-0.6579
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01058,0.00744,0.089,0.000,-0.9179,-0.7029

## FABLE52 (turn 2)

**PRACTICE PASS 3**

## What pass 2 told me

- **My change made things worse, so I am reverting it.** AUROC fell from 0.939 to 0.827, well below my 0.90 prediction. The two passes used different images, but the per-filter separations are almost identical in both batches (Sobel filters 0.06–0.08 both times), so the batches are equally hard and the drop is real.
- **Lung-row brightness carries no class signal.** Dividing the filter-0 contribution by its weight (2.6 × 8 cells) gives a mean lung-row brightness of 0.471 on normal and 0.477 on pneumonia. The term contributed about +9.8 and +9.9 to the logit, so it added only image-to-image noise from exposure, body size and background in the lateral cells.
- **It is not a usable contrast normaliser either.** The low-scoring pneumonia images (many below 0.1) are what I would expect if brightness and edge energy do not move together across images.
- **The edge terms still work as designed.** Every edge filter has higher lung-row energy on normal, with pneumonia at roughly 72–75% of normal. The class gap from edges alone is about 3 logits.
- **Even v1 did not beat the best single filter.** Sobel y averaged over all 16 cells would alone give about 0.94 on batch 1 and 0.92 on batch 2. So the edge-contrast signal is doing nearly all the work, and I should stop diluting it.

## Change for pass 3: one change only

- **Filter 0:** all weights set to 0. The readout no longer uses brightness anywhere.
- **Filters 1–15:** identical to v2. Weights are negative in the lung rows and zero in the outer rows, with the three vertical-stripe Gabors at half weight. That halving has not been tested on its own; it moves the class gap by only about 0.1 logit, so I leave it for now.
- **Bias:** +10.0. Without the brightness term a bias is needed, because the logit is now "bias minus lung edge energy". The edge terms summed to roughly −11.6 on normal and −8.6 on pneumonia in pass 2, so I chose a round constant between the two. It is a calibration constant taken from the report and does not affect AUROC.

This readout is the pure form of the hypothesis "crisp rib, heart and vessel edges inside the lung rows mean aerated lungs". It ignores black bars and outer-row content, so it does not use the framing cue.

Its known weakness is that it is not invariant to image contrast. A hospital with different contrast processing would shift all logits, which would hurt accuracy at 0.5 more than AUROC within that hospital.

## What I will check

- Whether lung-row edges alone come close to the roughly 0.93 that the all-cell filter means suggest. If they fall clearly short, the outer rows carry extra signal, and I will have to decide how much of that framing-related signal to let back in.
- Whether the class mean probabilities straddle 0.5.

## Predicted AUROC

About 0.90 on this batch (range 0.87–0.93).

```python
# readout_v3.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = slice(1, 3)   # rows 1 and 2 of the 4x4 grid: the lung fields

    # ---- Filter 0: brightness. Not used (lung-row brightness was the same in both classes: pure noise).

    # ---- Filter 1: Sobel x. Chest-wall->lung (col 0) and heart->lung (col 2) borders: crisp = normal.
    sx_cols = np.array([1.0, 0.5, 1.0, 0.5])
    W[1, 1, :] = -6.0 * sx_cols
    W[1, 2, :] = -6.0 * sx_cols

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    W[2, lung_rows, :] = -6.0

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    W[3, lung_rows, :] = -10.0

    # ---- Fine Gabors (2.5 px): filters 4..7 ; vertical-stripe one (4) halved.
    W[4, lung_rows, :] = -4.0
    W[5:8, lung_rows, :] = -8.0

    # ---- Medium Gabors (4 px): filters 8..11 ; vertical-stripe one (8) halved.
    W[8, lung_rows, :] = -5.0
    W[9:12, lung_rows, :] = -10.0

    # ---- Coarse Gabors (6 px): filters 12..15 ; vertical-stripe one (12) halved.
    W[12, lung_rows, :] = -5.0
    W[13:16, lung_rows, :] = -10.0

    # ---- Bias: round calibration constant between the two classes' typical edge totals.
    bias = 10.0

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 3/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8611 | accuracy 0.7969 | sensitivity 0.7912 | specificity 0.8108
mean P(pneumonia): pneumonia images 0.7443, normal images 0.2977
practice_image_id,label,p_pneumonia
P01903,0,0.0016
P01685,0,0.1646
P01303,0,0.1597
P00718,0,0.4872
P04427,1,0.8742
P02816,1,0.8926
P03855,1,0.5574
P04071,1,0.7233
P05166,1,0.9415
P03272,1,0.8792
P04488,1,0.9764
P01236,0,0.3048
P03393,1,0.8808
P01170,0,0.0559
P05056,1,0.9381
P05224,1,0.9545
P03318,1,0.9404
P04446,1,0.9305
P04444,1,0.9365
P05380,1,0.9744
P02781,1,0.9940
P03016,1,0.9360
P01059,0,0.0968
P04123,1,0.2559
P04091,1,0.8752
P02914,1,0.8116
P02079,1,0.1822
P05525,1,0.4535
P01550,0,0.4706
P02550,1,0.6140
P00768,0,0.0053
P01373,0,0.4561
P04090,1,0.9675
P04910,1,0.5450
P05725,1,0.3103
P01769,0,0.0283
P01692,0,0.0226
P02955,1,0.8369
P03086,1,0.9658
P04502,1,0.9829
P05167,1,0.0985
P05107,1,0.7749
P05804,1,0.8002
P01867,0,0.2590
P01498,0,0.1691
P03631,1,0.9703
P05032,1,0.2922
P02358,1,0.9035
P05225,1,0.9484
P02551,1,0.4424
P05580,1,0.9871
P05058,1,0.9500
P02164,1,0.1557
P00789,0,0.0270
P01198,0,0.7344
P00854,0,0.5858
P02915,1,0.9855
P01021,0,0.1361
P05641,1,0.8938
P01962,1,0.9521
P03373,1,0.9538
P04491,1,0.4609
P03222,1,0.9338
P02558,1,0.8292
P01111,0,0.7095
P03199,1,0.9026
P04340,1,0.7730
P04482,1,0.8567
P04310,1,0.8330
P05120,1,0.9831
P05027,1,0.9853
P05653,1,0.3370
P02068,1,0.5956
P04292,1,0.9797
P04988,1,0.9685
P03351,1,0.9679
P01508,0,0.7729
P02037,1,0.9618
P05252,1,0.9914
P05031,1,0.1357
P05159,1,0.7823
P05421,1,0.9132
P02178,1,0.8942
P01046,0,0.3631
P00749,0,0.1123
P03117,1,0.4353
P02067,1,0.9400
P01461,0,0.4238
P02972,1,0.9919
P01334,0,0.3707
P01689,0,0.2839
P01998,1,0.8657
P03454,1,0.8828
P04426,1,0.0321
P02476,1,0.8314
P05060,1,0.8643
P04500,1,0.9466
P04869,1,0.7565
P04208,1,0.0539
P02548,1,0.3605
P03780,1,0.3086
P02796,1,0.5141
P01399,0,0.1490
P04089,1,0.7849
P02131,1,0.1647
P04504,1,0.8584
P03542,1,0.9690
P01382,0,0.7424
P03727,1,0.7059
P00751,0,0.2604
P01326,0,0.1094
P01566,0,0.2213
P01603,0,0.0369
P04232,1,0.9562
P04837,1,0.9665
P03670,1,0.9813
P04603,1,0.7381
P01512,0,0.1733
P02365,1,0.1877
P02782,1,0.7075
P05270,1,0.9172
P02271,1,0.9816
P03635,1,0.9503
P03305,1,0.9489
P04623,1,0.7076
P00734,0,0.2486
P02798,1,0.9124
P02557,1,0.1856
P02398,1,0.2227
P02101,1,0.9584
P01238,0,0.0332
P04124,1,0.9696
P04946,1,0.0248
P02508,1,0.9961
P02540,1,0.9903
P04498,1,0.9016
P05537,1,0.9720
P03534,1,0.9804
P01817,0,0.0662
P03048,1,0.8710
P05823,1,0.7989
P05739,1,0.9870
P02477,1,0.1437
P05555,1,0.2953
P01804,0,0.2778
P00776,0,0.4248
P01141,0,0.1593
P02631,1,0.7896
P00684,0,0.0033
P00853,0,0.7568
P01176,0,0.0240
P00798,0,0.4068
P01005,0,0.7166
P00840,0,0.1602
P03315,1,0.9884
P04436,1,0.9200
P02027,1,0.9435
P01564,0,0.3589
P04503,1,0.9909
P01402,0,0.0576
P04450,1,0.9731
P01254,0,0.3358
P03087,1,0.9468
P01467,0,0.9778
P00748,0,0.0459
P05165,1,0.0752
P04429,1,0.9648
P03047,1,0.9094
P04119,1,0.9200
P03120,1,0.6588
P01971,1,0.9307
P03035,1,0.1878
P04428,1,0.9532
P04639,1,0.5101
P03129,1,0.9529
P02553,1,0.5897
P02360,1,0.8132
P04622,1,0.1741
P01941,0,0.9184
P01243,0,0.1886
P05673,1,0.9086
P05584,1,0.9672
P01698,0,0.2648
P04487,1,0.9199
P02620,1,0.5818
P04434,1,0.9222
P03069,1,0.4554
P02124,1,0.9493
P05055,1,0.8397
P01542,0,0.0507
P01800,0,0.1466
P01471,0,0.1193
P05615,1,0.9499
P00857,0,0.2873
P02783,1,0.9094
P01973,1,0.7996
P01171,0,0.0252
P04937,1,0.8913
P04439,1,0.7883
P04777,1,0.9838
P03243,1,0.4684
P01218,0,0.0307
P01150,0,0.0200
P03374,1,0.9525
P01390,0,0.5006
P02552,1,0.9009
P00977,0,0.4653
P02779,1,0.1093
P02361,1,0.0753
P05590,1,0.9723
P03516,1,0.9772
P00852,0,0.1800
P04833,1,0.8847
P03180,1,0.9335
P02897,1,0.1350
P02455,1,0.3531
P03892,1,0.7331
P04388,1,0.9816
P00874,0,0.2598
P05558,1,0.9533
P01454,0,0.8307
P00761,0,0.7727
P01805,0,0.2931
P03668,1,0.5005
P04104,1,0.7986
P05129,1,0.8269
P01586,0,0.0060
P02208,1,0.0356
P05407,1,0.9235
P04336,1,0.8768
P04337,1,0.8785
P04950,1,0.8734
P05244,1,0.9896
P02391,1,0.9824
P02549,1,0.1099
P03353,1,0.9513
P01558,0,0.3912
P05054,1,0.9639
P01773,0,0.3664
P01257,0,0.1933
P03633,1,0.7650
P03383,1,0.6276
P05368,1,0.7210
P01379,0,0.3674
P01110,0,0.2573
P04289,1,0.2167
P05155,1,0.9155
P05776,1,0.4405
P01743,0,0.5497
P01190,0,0.5979
P04389,1,0.9275
P03861,1,0.4892
P05338,1,0.5118
P02740,1,0.8015
P03241,1,0.9208
P04605,1,0.0798
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41531,0.33242,0.208,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02906,0.01858,0.090,0.000,-1.3890,-0.9991
2,Sobel y (horizontal edges),0.03618,0.02585,0.092,0.000,-1.7892,-1.2573
3,Laplacian,0.01386,0.00964,0.101,0.000,-1.3246,-0.9772
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00282,0.00214,0.202,0.000,-0.1172,-0.0999
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00352,0.00231,0.104,0.000,-0.3013,-0.2181
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00411,0.00308,0.109,0.000,-0.2413,-0.1732
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00366,0.00240,0.106,0.000,-0.3167,-0.2259
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00838,0.00594,0.156,0.000,-0.4425,-0.3553
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00783,0.00540,0.097,0.000,-0.7188,-0.5389
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01203,0.00862,0.080,0.000,-0.8788,-0.6312
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00803,0.00551,0.100,0.000,-0.7492,-0.5507
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00879,0.00628,0.138,0.000,-0.4305,-0.3435
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01008,0.00715,0.098,0.000,-0.8694,-0.6664
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01152,0.00829,0.082,0.000,-0.8565,-0.6314
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01029,0.00725,0.098,0.000,-0.9008,-0.6777

## FABLE52 (turn 3)

**PRACTICE PASS 4**

## What pass 3 told me

- **Removing brightness helped, but less than I predicted.** AUROC was 0.861 against my 0.90 prediction. The best single filter averaged over all 16 cells would give about 0.91 on this batch, so v3 is about 0.05 short of it, where v2 was about 0.10 short on its batch.
- **Calibration is now fine.** Sensitivity was 0.79 and specificity 0.81 with bias +10, and the class mean probabilities (0.74 and 0.30) straddle 0.5.
- **The remaining gap to the all-cell filter means is mostly the black bars.** I split Sobel x into lung rows and outer rows using its contribution and weights. These are rough figures, because the lung-row value is weighted by my column weights.

| Sobel x, batch 3 | Normal | Pneumonia | Ratio |
|---|---|---|---|
| Lung rows (1–2) | about 0.039 | about 0.028 | 0.72 |
| Outer rows (0, 3) | about 0.020 | about 0.009 | 0.48 |

- **The outer-row ratio matches the padding.** From the pass-2 brightness figures, roughly 80% of the outer rows is image content on normal films and roughly 40% on pneumonia films, which is the same ratio of about 0.5. Padding has zero edges, so any readout that sums edges over the outer rows is partly measuring bar thickness.
- **I am still leaving the outer rows at zero.** Bar thickness is this archive's framing habit, not lung disease. The cost on this hospital's images is real: v1, which used the bars through brightness, scored 0.939 on batch 1.

## This pass: v3 unchanged, as a baseline

The practice images cycle, so this pass runs on essentially the same images as pass 1. I am resubmitting v3 exactly as it was, for two reasons.

- **I need a same-image baseline.** With about 70 normal images per batch, AUROC differences between batches are about ±0.02–0.03 from sampling alone. My remaining ideas are each probably worth about that much, so I can only judge them against v3 on the same images.
- **It measures what the framing cue is worth.** Comparing v3 with v1 on the same images tells me how much AUROC on this hospital I am giving up by ignoring the bars. I will report that trade-off with the final file.

## Changes I plan to test next, one at a time

1. **Vertical-stripe Gabors as a contrast reference.** Filters 4, 8 and 12 are the least class-dependent in the lung rows (pneumonia/normal ratio 0.80–0.85, against 0.70–0.75 for the others). They mostly see the spine, mediastinal borders and wires. I would give them a small positive weight, so the readout asks whether rib and vessel energy is low relative to that image's own sharpness.
2. **Sobel x only where it sees a lung border.** After the ReLU, Sobel x in column 3 mainly sees the skin–background edge and arm bones, and in column 1 mainly the spine. I would set those to zero.
3. **More weight on the medial lung cells.** Columns 1–2 hold most of the lung area. Columns 0 and 3 are half chest wall, arms, background and the "R" marker.

## Predicted AUROC

About 0.88 on this batch (range 0.85–0.91). This batch looked easier than batch 3 on the filter separations.

```python
# readout_v3.py  (unchanged; baseline re-run on the first practice batch)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = slice(1, 3)   # rows 1 and 2 of the 4x4 grid: the lung fields

    # ---- Filter 0: brightness. Not used (lung-row brightness was the same in both classes: pure noise).

    # ---- Filter 1: Sobel x. Chest-wall->lung (col 0) and heart->lung (col 2) borders: crisp = normal.
    sx_cols = np.array([1.0, 0.5, 1.0, 0.5])
    W[1, 1, :] = -6.0 * sx_cols
    W[1, 2, :] = -6.0 * sx_cols

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    W[2, lung_rows, :] = -6.0

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    W[3, lung_rows, :] = -10.0

    # ---- Fine Gabors (2.5 px): filters 4..7 ; vertical-stripe one (4) halved.
    W[4, lung_rows, :] = -4.0
    W[5:8, lung_rows, :] = -8.0

    # ---- Medium Gabors (4 px): filters 8..11 ; vertical-stripe one (8) halved.
    W[8, lung_rows, :] = -5.0
    W[9:12, lung_rows, :] = -10.0

    # ---- Coarse Gabors (6 px): filters 12..15 ; vertical-stripe one (12) halved.
    W[12, lung_rows, :] = -5.0
    W[13:16, lung_rows, :] = -10.0

    # ---- Bias: round calibration constant between the two classes' typical edge totals.
    bias = 10.0

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 4/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8808 | accuracy 0.8047 | sensitivity 0.8063 | specificity 0.8000
mean P(pneumonia): pneumonia images 0.7381, normal images 0.2755
practice_image_id,label,p_pneumonia
P03783,1,0.2285
P01107,0,0.0953
P04604,1,0.6511
P05699,1,0.4266
P02496,1,0.1039
P05502,1,0.9268
P00678,0,0.0862
P03021,1,0.9168
P05357,1,0.3914
P05746,1,0.9831
P01914,0,0.2621
P04908,1,0.7702
P04433,1,0.9681
P05168,1,0.9777
P03118,1,0.3837
P03891,1,0.8185
P02974,1,0.3011
P00698,0,0.7234
P01548,0,0.8061
P03352,1,0.9308
P05696,1,0.6347
P02353,1,0.1346
P01763,0,0.0702
P02163,1,0.9312
P00775,0,0.1911
P02179,1,0.6665
P05811,0,0.6466
P04437,1,0.5118
P01654,0,0.1619
P02053,1,0.9098
P03514,1,0.8456
P03434,1,0.9866
P01287,0,0.2519
P03126,1,0.6622
P01915,0,0.2337
P05775,1,0.4884
P05570,1,0.8383
P05057,1,0.6875
P00760,0,0.0616
P04940,1,0.8222
P04256,1,0.7007
P04906,1,0.9251
P03664,1,0.4674
P04954,1,0.7190
P04078,1,0.9211
P05269,1,0.7998
P00952,0,0.1504
P05809,0,0.5151
P04939,1,0.9077
P04495,1,0.9533
P05821,1,0.9725
P01172,0,0.0585
P03015,1,0.9370
P00821,0,0.0237
P01401,0,0.0470
P03024,1,0.9066
P05105,1,0.7331
P01118,0,0.4133
P03846,1,0.8970
P00665,0,0.0221
P05240,1,0.9929
P02183,1,0.9873
P03027,1,0.9335
P01570,0,0.5539
P02533,1,0.0686
P04609,1,0.9409
P04970,1,0.8963
P03860,1,0.1917
P04499,1,0.9812
P03304,1,0.9316
P02531,1,0.0501
P04468,1,0.9080
P02397,1,0.5087
P01128,0,0.3344
P00628,0,0.0418
P02682,1,0.5731
P03858,1,0.7980
P03894,1,0.9230
P05130,1,0.8703
P02273,1,0.9012
P03242,1,0.6397
P04835,1,0.9332
P04814,1,0.8813
P04432,1,0.6484
P03028,1,0.9736
P05226,1,0.7240
P05127,1,0.9165
P04079,1,0.9725
P04955,1,0.0709
P02180,1,0.6663
P04501,1,0.9701
P02504,1,0.6784
P02300,1,0.7940
P04836,1,0.0266
P02743,1,0.8446
P03244,1,0.5762
P04126,1,0.8837
P04443,1,0.7072
P05516,1,0.6314
P03025,1,0.9374
P01360,0,0.0329
P03317,1,0.7454
P02339,1,0.8334
P02973,1,0.9830
P04947,1,0.5001
P00729,0,0.1171
P01931,0,0.0771
P03355,1,0.9018
P04447,1,0.9660
P02554,1,0.9819
P04451,1,0.3492
P03036,1,0.7251
P00862,0,0.2371
P02408,1,0.3288
P05672,1,0.8632
P05738,1,0.9500
P05369,1,0.9832
P03319,1,0.5076
P00816,0,0.1079
P01533,0,0.2754
P01735,0,0.2123
P03639,1,0.8866
P05586,1,0.9849
P00679,0,0.4131
P04490,1,0.9327
P01047,0,0.5822
P02052,1,0.3108
P03026,1,0.7283
P02191,1,0.9928
P05208,1,0.9873
P02797,1,0.7016
P03782,1,0.6250
P00638,0,0.1094
P05808,0,0.9196
P04904,1,0.9398
P02152,1,0.9856
P01972,1,0.9589
P03839,1,0.9423
P03632,1,0.9877
P04483,1,0.9298
P02362,1,0.8751
P02368,1,0.8835
P05807,1,0.9552
P03072,1,0.2162
P03181,1,0.2310
P02272,1,0.9773
P05358,1,0.7876
P01963,1,0.8945
P02207,1,0.4191
P04467,1,0.9033
P02911,1,0.9479
P01109,0,0.3743
P00861,0,0.1121
P03354,1,0.8813
P02033,1,0.5405
P01381,0,0.0051
P00802,0,0.0189
P03294,1,0.9507
P00858,0,0.2620
P04936,1,0.9631
P02777,1,0.6554
P02555,1,0.9835
P02185,1,0.9502
P02080,1,0.8156
P01678,0,0.5537
P01119,0,0.2376
P01032,0,0.1739
P04867,1,0.9239
P00866,0,0.3206
P03929,1,0.1056
P04602,1,0.6939
P03392,1,0.9507
P04128,1,0.4029
P04438,1,0.9103
P05806,1,0.8443
P03269,1,0.7546
P05654,1,0.7566
P05161,1,0.6788
P01388,0,0.0064
P00687,0,0.3843
P01658,0,0.0776
P04907,1,0.9599
P02383,1,0.8229
P02630,1,0.6222
P02752,1,0.9263
P03017,1,0.9217
P01252,0,0.2578
P04309,1,0.7324
P04909,1,0.9458
P01801,0,0.3184
P05408,1,0.9733
P05318,1,0.2568
P03263,1,0.6915
P04260,1,0.8605
P02912,1,0.9866
P04638,1,0.4477
P04158,1,0.9711
P00728,0,0.2779
P04989,1,0.9444
P04449,1,0.2912
P04258,1,0.1348
P03014,1,0.9324
P02681,1,0.9089
P05422,1,0.3785
P02359,1,0.9070
P01707,0,0.5915
P01856,0,0.0040
P05773,1,0.9923
P01978,1,0.9908
P00855,0,0.6096
P04621,1,0.8576
P01023,0,0.0662
P01126,0,0.6221
P03013,1,0.9633
P03533,1,0.9464
P04969,1,0.5073
P01513,0,0.4713
P01950,0,0.9286
P05442,1,0.2797
P05026,1,0.9361
P01444,0,0.3535
P02184,1,0.9431
P03182,1,0.8795
P05375,1,0.9454
P01543,0,0.6360
P02503,1,0.1522
P00746,0,0.1418
P04905,1,0.9129
P04496,1,0.1047
P00797,0,0.0157
P04068,1,0.9610
P01662,0,0.1272
P02776,1,0.2031
P01122,0,0.4997
P03122,1,0.4994
P02392,1,0.0827
P05745,1,0.4987
P01314,0,0.0072
P02270,1,0.8638
P03349,1,0.7168
P01274,0,0.2826
P03034,1,0.9923
P02454,1,0.0328
P01235,0,0.2682
P05460,1,0.5224
P05121,1,0.9911
P04431,1,0.0560
P05569,1,0.8822
P02954,1,0.9429
P03116,1,0.9770
P05794,1,0.7488
P02396,1,0.8117
P02034,1,0.9537
P02763,1,0.8203
P01686,0,0.0672
P04081,1,0.3488
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42687,0.33755,0.195,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02967,0.01875,0.069,0.000,-1.3895,-1.0014
2,Sobel y (horizontal edges),0.03735,0.02590,0.063,0.000,-1.8200,-1.2580
3,Laplacian,0.01428,0.00979,0.083,0.000,-1.3336,-0.9889
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00289,0.00219,0.184,0.000,-0.1159,-0.1035
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00367,0.00235,0.081,0.000,-0.3086,-0.2212
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00418,0.00305,0.106,0.000,-0.2413,-0.1716
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00376,0.00244,0.082,0.000,-0.3195,-0.2290
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00856,0.00614,0.142,0.000,-0.4407,-0.3674
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00810,0.00549,0.077,0.000,-0.7393,-0.5479
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01220,0.00863,0.074,0.000,-0.8938,-0.6327
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00817,0.00560,0.083,0.000,-0.7521,-0.5602
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00897,0.00646,0.126,0.000,-0.4302,-0.3543
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00727,0.083,0.000,-0.8898,-0.6796
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01171,0.00833,0.073,0.000,-0.8704,-0.6367
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01044,0.00737,0.086,0.000,-0.9020,-0.6912

## FABLE52 (turn 4)

**PRACTICE PASS 5**

## What pass 4 told me

- **The baseline is 0.881.** The practice set has 782 images, so this batch was 14 new images plus 242 of the 256 from pass 1. On nearly the same images, v1 scored 0.939 and v3 scores 0.881, in line with my 0.88 prediction.
- **So the framing cue is worth about 0.06 AUROC on this hospital's images.** I am still leaving it out. A cue that comes from how the film was cropped is not evidence about the lungs, and I do not expect it to hold at another hospital.
- **Calibration is stable.** Sensitivity was 0.81 and specificity 0.80 with bias +10.
- **The edge terms are consistent.** Lung-row edge energy on pneumonia is about 73% of normal in every batch.

## A second artifact, in the lateral columns

Looking at the 16 examples again, columns 0 and 3 of the lung rows contain more than lung:

- **The burned-in "R" marker.** On most normal examples it sits at mid-height on the left edge (grid row 1, column 0). On most pneumonia examples it is small and in the top-left corner (row 0, which I already ignore). A white letter on a dark background is a strong edge source, and my readout counts it as evidence for normal.
- **The skin-to-background edge and the arms.** Normal films often show black background beside the chest. The wider pneumonia films are usually filled with soft tissue to the edge. This is again framing rather than lung.
- **Only about half of each lateral cell is lung.**

## Change for pass 5: one change only

- **Columns 0 and 3:** all weights set to 0, for every filter.
- **Columns 1 and 2:** weights doubled, so the logit scale and the bias of +10 stay roughly comparable. These cells hold most of both lungs, the hila and the heart borders.
- **Sobel x:** keeps its pattern of half weight in column 1 and full weight in column 2 (heart into left lung).
- **Everything else:** as in v3, including half weight on the vertical-stripe Gabors and no brightness term.

## How I will judge it

- This batch is mostly the pass-2 images, where I have no v3 run. On the other two batches v3 was about 0.05 below the best all-cell single-filter figure, which was 0.92 on this batch, so the baseline here is roughly 0.87.
- **About equal or better:** I keep medial-only, because it removes a known artifact.
- **Clearly worse (below about 0.84):** the lateral lung carries real weight, and I will go back to v3's columns and consider dropping only the marker cell.
- The filter contributions will also give me the pneumonia/normal energy ratio in the medial cells, to compare with the 0.73 seen across all lung-row cells.

Tests of the vertical-stripe reference and the Sobel-x columns will follow on the batches where I do have v3 baselines.

## Predicted AUROC

About 0.86 (range 0.83–0.89).

```python
# readout_v4.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # half as many cells as v3 -> double the weights

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): vertical-stripe one (4) at half weight.
    put(4, -4.0)
    for f in (5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): vertical-stripe one (8) at half weight.
    put(8, -5.0)
    for f in (9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): vertical-stripe one (12) at half weight.
    put(12, -5.0)
    for f in (13, 14, 15):
        put(f, -10.0)

    # ---- Bias: same round calibration constant as v3 (to be re-checked against this pass's report).
    bias = 10.0

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 5/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9072 | accuracy 0.8320 | sensitivity 0.7938 | specificity 0.9516
mean P(pneumonia): pneumonia images 0.7765, normal images 0.1731
practice_image_id,label,p_pneumonia
P01862,0,0.0707
P02953,1,0.9938
P05374,1,0.9936
P00791,0,0.0392
P04440,1,0.0189
P03413,1,0.8542
P05818,1,0.9821
P03083,1,0.4207
P04067,1,0.9799
P04990,1,0.9440
P01635,0,0.0564
P03634,1,0.9937
P03198,1,0.9188
P03303,1,0.9337
P02896,1,0.9273
P01036,0,0.1780
P02571,1,0.0541
P03637,1,0.9615
P01677,0,0.0029
P03859,1,0.3590
P02569,1,0.9122
P04159,1,0.9513
P02584,1,0.9529
P04290,1,0.9933
P03270,1,0.9564
P02873,1,0.7957
P04072,1,0.9677
P02132,1,0.3984
P05469,1,0.0728
P05028,1,0.9897
P03893,1,0.2947
P05587,1,0.6113
P04607,1,0.5400
P05241,1,0.9779
P00701,0,0.1396
P02267,1,0.7659
P02583,1,0.4212
P00661,0,0.0161
P02888,1,0.3504
P02987,1,0.9660
P01294,0,0.4194
P05793,1,0.9964
P03336,1,0.9654
P05239,1,0.9727
P01211,0,0.0214
P03730,1,0.9574
P03322,1,0.9273
P04339,1,0.9868
P02073,1,0.9505
P04452,1,0.9908
P02679,1,0.9519
P01984,1,0.1375
P03271,1,0.1163
P01883,0,0.1363
P04120,1,0.7761
P05126,1,0.9706
P01922,0,0.1868
P04088,1,0.2320
P01474,0,0.0861
P02169,1,0.9524
P01736,0,0.0245
P01783,0,0.4292
P05717,1,0.9853
P04637,1,0.9896
P01997,1,0.0294
P05106,1,0.8934
P01250,0,0.0253
P05125,1,0.9629
P02952,1,0.9769
P03665,1,0.9696
P01206,0,0.0605
P03725,1,0.9857
P01794,0,0.1560
P00620,0,0.1934
P00856,0,0.1901
P01728,0,0.0513
P04868,1,0.9552
P05517,1,0.3532
P01304,0,0.0687
P01479,0,0.0574
P04778,1,0.9887
P02081,1,0.9766
P03845,1,0.9879
P01279,0,0.0204
P04338,1,0.9801
P01313,0,0.3160
P02038,1,0.8500
P04105,1,0.9792
P03320,1,0.9853
P02268,1,0.9917
P04073,1,0.9681
P03438,1,0.9820
P01404,0,0.4011
P03840,1,0.9928
P05616,1,0.5178
P03372,1,0.8667
P05805,1,0.9747
P02095,1,0.9897
P00753,0,0.0212
P04066,1,0.0357
P03857,1,0.9843
P04341,1,0.3671
P03223,1,0.3822
P00639,0,0.1507
P01483,0,0.1323
P02784,1,0.9718
P04082,1,0.4402
P01821,0,0.0939
P04505,1,0.4787
P02556,1,0.0748
P05029,1,0.9970
P04834,1,0.9511
P04816,1,0.8328
P05304,1,0.9890
P02100,1,0.9959
P04952,1,0.9052
P02842,1,0.5808
P05494,1,0.9572
P02874,1,0.9446
P05737,1,0.9875
P04606,1,0.9621
P04257,1,0.9228
P05634,1,0.9941
P01028,0,0.1571
P04209,1,0.9193
P04815,1,0.9394
P03022,1,0.9810
P03295,1,0.9793
P04497,1,0.9935
P01342,0,0.0569
P03849,1,0.7047
P05209,1,0.9747
P00745,0,0.1100
P01035,0,0.4093
P02561,1,0.6272
P01422,0,0.2436
P02364,1,0.0053
P04938,1,0.9694
P05242,1,0.9857
P03316,1,0.9544
P05548,1,0.8579
P02913,1,0.9737
P03121,1,0.8461
P05030,1,0.9870
P01502,0,0.3998
P01300,0,0.1350
P00663,0,0.1495
P02916,1,0.9779
P05412,1,0.9949
P02645,1,0.9840
P04991,1,0.8530
P04311,1,0.0875
P01819,0,0.0495
P04259,1,0.8220
P02988,1,0.0099
P03856,1,0.9615
P01611,0,0.3487
P00946,0,0.0568
P00770,0,0.0149
P05612,1,0.9793
P05243,1,0.9950
P01258,0,0.1684
P04127,1,0.9799
P04968,1,0.9892
P05585,1,0.0136
P02181,1,0.8968
P05160,1,0.0891
P00954,0,0.2834
P03245,1,0.2755
P01013,0,0.2574
P04125,1,0.9354
P02369,1,0.5627
P03638,1,0.9675
P02384,1,0.0816
P05518,1,0.9926
P03848,1,0.0665
P02026,1,0.9368
P03196,1,0.7525
P04070,1,0.9506
P03779,1,0.1196
P01690,0,0.0089
P00803,0,0.0166
P04064,1,0.5633
P05128,1,0.9535
P04951,1,0.7986
P02570,1,0.2453
P04157,1,0.9956
P04279,1,0.9404
P05059,1,0.4553
P01681,0,0.1784
P01403,0,0.3086
P01615,0,0.1112
P02898,1,0.9088
P01010,0,0.7861
P04953,1,0.9228
P02619,1,0.8609
P05554,1,0.9906
P04779,1,0.2446
P02917,1,0.0252
P03669,1,0.9970
P03636,1,0.9920
P02680,1,0.9835
P03371,1,0.8251
P04069,1,0.9869
P03728,1,0.9697
P01660,0,0.1022
P00863,0,0.1928
P04435,1,0.9628
P05245,1,0.7681
P04210,1,0.6823
P03023,1,0.9490
P03847,1,0.9615
P05583,1,0.4851
P02074,1,0.9068
P04207,1,0.9420
P02644,1,0.9763
P01117,0,0.3388
P02512,1,0.9840
P04448,1,0.9352
P02965,1,0.1243
P04233,1,0.8424
P00648,0,0.5772
P05819,1,0.8045
P03453,1,0.9511
P03726,1,0.9543
P04608,1,0.0908
P04280,1,0.9718
P05210,1,0.4159
P00654,0,0.2644
P01522,0,0.0200
P04445,1,0.9952
P03663,1,0.9972
P01490,0,0.2666
P05207,1,0.1361
P03114,1,0.7104
P05251,1,0.9866
P00747,0,0.0981
P05356,1,0.9850
P03729,1,0.0871
P02494,1,0.9988
P02532,1,0.9890
P03781,1,0.9852
P02407,1,0.9976
P03370,1,0.8231
P05635,1,0.9319
P02509,1,0.0540
P03350,1,0.9976
P02076,1,0.9055
P05810,0,0.7260
P02778,1,0.8497
P03458,1,0.9760
P03068,1,0.8853
P01396,0,0.0143
P01145,0,0.0520
P05774,1,0.9855
P00695,0,0.0862
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42187,0.33491,0.211,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02983,0.01911,0.073,0.000,-1.3088,-0.8089
2,Sobel y (horizontal edges),0.03779,0.02622,0.076,0.000,-2.0758,-1.3358
3,Laplacian,0.01430,0.00981,0.081,0.000,-1.3402,-0.8795
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00219,0.185,0.000,-0.0982,-0.0640
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00364,0.00235,0.081,0.000,-0.2974,-0.1879
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00426,0.00312,0.093,0.000,-0.3286,-0.2181
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00378,0.00244,0.083,0.000,-0.3050,-0.1958
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00863,0.00618,0.138,0.000,-0.3833,-0.2369
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00806,0.00553,0.088,0.000,-0.7415,-0.4710
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01223,0.00874,0.079,0.000,-1.1412,-0.7531
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00824,0.00565,0.088,0.000,-0.7550,-0.4843
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00904,0.00652,0.122,0.000,-0.3887,-0.2440
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01034,0.00733,0.091,0.000,-0.9163,-0.5916
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00842,0.079,0.000,-1.0607,-0.7022
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01052,0.00743,0.090,0.000,-0.9317,-0.6047

## FABLE52 (turn 5)

**PRACTICE PASS 6**

## What pass 5 told me

- **Medial-only scored 0.907, above my 0.86 prediction, but this is not yet a like-for-like result.** I have no v3 run on these images. My "baseline of roughly 0.87" was an estimate from the gap to the best all-cell single filter (about 0.05 on the other two batches); here that gap is under 0.02. That is encouraging, but it is not a measurement.
- **The medial cells separate the classes better.** Summing the contributions, pneumonia edge energy is about 64% of normal in the medial lung cells, against about 73% across all eight lung-row cells in v3. This fits my reading that the lateral columns add framing and marker content rather than lung signal.
- **My explanation for the vertical-stripe Gabors was wrong.** In the medial cells, filters 4, 8 and 12 have pneumonia/normal ratios of 0.62–0.65, the same as every other filter. Their weak whole-image separation came from the lateral and outer cells, not from the spine. This means two things:
  - the "contrast reference" idea from my last message is dropped, because these filters carry the same signal as the rest;
  - the half weight I gave them has no remaining justification in a medial-only readout. I will test restoring full weight, but not in this pass.
- **Calibration is lopsided.** Sensitivity was 0.79 and specificity 0.95. The class mean logits sit almost symmetrically around zero (about −2.1 and +2.2), but the pneumonia scores are more spread out, with a tail of normal-looking pneumonia films.

## This pass: the same weights, on the batch where v3 has a baseline

Pass 6 runs on images 498–753, which is 242 of the 256 images from pass 3, where v3 scored 0.861. So I am sending the v4 weights unchanged. This is the same-image test of "drop the lateral columns" that pass 5 could not give me.

The only edit is the bias, from +10.0 to +10.5. It is a round half-logit step towards the normal side to pull sensitivity and specificity closer together. It cannot change AUROC, so it does not disturb the comparison.

## How I will judge it

- **Clearly above 0.861 (about 0.88 or more):** medial-only is confirmed and becomes the new base.
- **About equal:** I still keep it, since it removes the marker and skin-edge artifacts at no cost.
- **Below:** pass 5 was a batch effect, and I return to v3's columns.

## Next tests, one at a time, against same-image baselines

1. Restore full weight on filters 4, 8 and 12 in the medial cells.
2. Sobel x columns: full weight on column 2 only (heart into left lung), or equal weight on both medial columns.
3. Upper versus lower lung row. Row 2 often contains the diaphragm and the stomach bubble, which are not lung.

## Predicted AUROC

About 0.89 on this batch (range 0.87–0.91).

```python
# readout_v4b.py  (v4 weights unchanged; bias 10.0 -> 10.5)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # half as many cells as v3 -> double the weights

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): vertical-stripe one (4) at half weight.
    put(4, -4.0)
    for f in (5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): vertical-stripe one (8) at half weight.
    put(8, -5.0)
    for f in (9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): vertical-stripe one (12) at half weight.
    put(12, -5.0)
    for f in (13, 14, 15):
        put(f, -10.0)

    # ---- Bias: round calibration constant, moved half a logit towards balancing sensitivity/specificity.
    bias = 10.5

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 6/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9075 | accuracy 0.8438 | sensitivity 0.8804 | specificity 0.7500
mean P(pneumonia): pneumonia images 0.8451, normal images 0.3030
practice_image_id,label,p_pneumonia
P04080,1,0.8954
P03662,1,0.9867
P05718,1,0.9074
P05642,1,0.9430
P01675,0,0.0703
P05740,1,0.6285
P02182,1,0.7668
P03115,1,0.1215
P04160,1,0.9494
P04387,1,0.9734
P03495,1,0.9458
P04430,1,0.9903
P04489,1,0.9897
P01928,0,0.0779
P01903,0,0.0007
P01685,0,0.1946
P01303,0,0.2517
P00718,0,0.4855
P04427,1,0.9369
P02816,1,0.8258
P03855,1,0.5868
P04071,1,0.9829
P05166,1,0.9444
P03272,1,0.9657
P04488,1,0.9941
P01236,0,0.3689
P03393,1,0.9483
P01170,0,0.0365
P05056,1,0.9964
P05224,1,0.9878
P03318,1,0.9945
P04446,1,0.9880
P04444,1,0.9683
P05380,1,0.9951
P02781,1,0.9956
P03016,1,0.9657
P01059,0,0.0302
P04123,1,0.0897
P04091,1,0.9852
P02914,1,0.9278
P02079,1,0.9432
P05525,1,0.9679
P01550,0,0.3223
P02550,1,0.9824
P00768,0,0.0152
P01373,0,0.4040
P04090,1,0.9958
P04910,1,0.9414
P05725,1,0.9699
P01769,0,0.0252
P01692,0,0.0254
P02955,1,0.9857
P03086,1,0.9871
P04502,1,0.9952
P05167,1,0.4894
P05107,1,0.9356
P05804,1,0.9423
P01867,0,0.1824
P01498,0,0.1373
P03631,1,0.9927
P05032,1,0.8356
P02358,1,0.9743
P05225,1,0.9842
P02551,1,0.9747
P05580,1,0.9955
P05058,1,0.9959
P02164,1,0.1054
P00789,0,0.0397
P01198,0,0.7049
P00854,0,0.7606
P02915,1,0.9866
P01021,0,0.2239
P05641,1,0.9919
P01962,1,0.9961
P03373,1,0.9947
P04491,1,0.7252
P03222,1,0.9535
P02558,1,0.6170
P01111,0,0.7143
P03199,1,0.9314
P04340,1,0.9823
P04482,1,0.9830
P04310,1,0.9857
P05120,1,0.9959
P05027,1,0.9932
P05653,1,0.5726
P02068,1,0.9012
P04292,1,0.9752
P04988,1,0.9934
P03351,1,0.9888
P01508,0,0.9204
P02037,1,0.9983
P05252,1,0.9981
P05031,1,0.5097
P05159,1,0.8413
P05421,1,0.9815
P02178,1,0.9333
P01046,0,0.5308
P00749,0,0.0632
P03117,1,0.8464
P02067,1,0.9945
P01461,0,0.6544
P02972,1,0.9950
P01334,0,0.2447
P01689,0,0.2249
P01998,1,0.9493
P03454,1,0.8246
P04426,1,0.2112
P02476,1,0.9858
P05060,1,0.8949
P04500,1,0.9828
P04869,1,0.8748
P04208,1,0.0707
P02548,1,0.2731
P03780,1,0.8863
P02796,1,0.7300
P01399,0,0.2033
P04089,1,0.9901
P02131,1,0.1212
P04504,1,0.9342
P03542,1,0.9849
P01382,0,0.2599
P03727,1,0.9860
P00751,0,0.1675
P01326,0,0.1823
P01566,0,0.1920
P01603,0,0.0115
P04232,1,0.9940
P04837,1,0.9952
P03670,1,0.9914
P04603,1,0.9831
P01512,0,0.2368
P02365,1,0.3909
P02782,1,0.7876
P05270,1,0.9838
P02271,1,0.9985
P03635,1,0.9890
P03305,1,0.9752
P04623,1,0.8559
P00734,0,0.5164
P02798,1,0.9920
P02557,1,0.0247
P02398,1,0.2413
P02101,1,0.9397
P01238,0,0.0132
P04124,1,0.9883
P04946,1,0.3228
P02508,1,0.9996
P02540,1,0.9988
P04498,1,0.9804
P05537,1,0.9971
P03534,1,0.9810
P01817,0,0.0540
P03048,1,0.9263
P05823,1,0.6960
P05739,1,0.9978
P02477,1,0.3288
P05555,1,0.6369
P01804,0,0.5258
P00776,0,0.2144
P01141,0,0.0935
P02631,1,0.5982
P00684,0,0.0020
P00853,0,0.5711
P01176,0,0.0059
P00798,0,0.3424
P01005,0,0.6963
P00840,0,0.2158
P03315,1,0.9980
P04436,1,0.9889
P02027,1,0.8496
P01564,0,0.5630
P04503,1,0.9985
P01402,0,0.2511
P04450,1,0.9746
P01254,0,0.2759
P03087,1,0.9891
P01467,0,0.9924
P00748,0,0.0420
P05165,1,0.1118
P04429,1,0.9835
P03047,1,0.9855
P04119,1,0.8176
P03120,1,0.9213
P01971,1,0.9962
P03035,1,0.5474
P04428,1,0.9794
P04639,1,0.7195
P03129,1,0.9116
P02553,1,0.9426
P02360,1,0.8778
P04622,1,0.0951
P01941,0,0.9816
P01243,0,0.2713
P05673,1,0.9923
P05584,1,0.8836
P01698,0,0.1547
P04487,1,0.9830
P02620,1,0.4595
P04434,1,0.9887
P03069,1,0.4667
P02124,1,0.9976
P05055,1,0.9940
P01542,0,0.1104
P01800,0,0.2021
P01471,0,0.1449
P05615,1,0.9948
P00857,0,0.3512
P02783,1,0.8552
P01973,1,0.9372
P01171,0,0.0935
P04937,1,0.9962
P04439,1,0.9257
P04777,1,0.9944
P03243,1,0.6498
P01218,0,0.1046
P01150,0,0.0038
P03374,1,0.9872
P01390,0,0.5545
P02552,1,0.9886
P00977,0,0.6582
P02779,1,0.5333
P02361,1,0.0505
P05590,1,0.9938
P03516,1,0.9966
P00852,0,0.2585
P04833,1,0.9821
P03180,1,0.9556
P02897,1,0.9056
P02455,1,0.4110
P03892,1,0.9309
P04388,1,0.9937
P00874,0,0.3699
P05558,1,0.8365
P01454,0,0.8730
P00761,0,0.5484
P01805,0,0.4569
P03668,1,0.4001
P04104,1,0.9212
P05129,1,0.9832
P01586,0,0.0164
P02208,1,0.0666
P05407,1,0.9643
P04336,1,0.9729
P04337,1,0.9855
P04950,1,0.9089
P05244,1,0.9989
P02391,1,0.9969
P02549,1,0.0880
P03353,1,0.9895
P01558,0,0.4308
P05054,1,0.9937
P01773,0,0.5812
P01257,0,0.3089
P03633,1,0.9601
P03383,1,0.7709
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41815,0.33335,0.200,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02948,0.01855,0.083,0.000,-1.2792,-0.7882
2,Sobel y (horizontal edges),0.03631,0.02586,0.088,0.000,-2.0209,-1.2786
3,Laplacian,0.01404,0.00963,0.091,0.000,-1.3225,-0.8473
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00287,0.00215,0.195,0.000,-0.0980,-0.0610
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00357,0.00230,0.094,0.000,-0.2959,-0.1822
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00412,0.00307,0.104,0.000,-0.3231,-0.2131
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00371,0.00239,0.097,0.000,-0.3010,-0.1894
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00850,0.00596,0.150,0.000,-0.3759,-0.2269
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00792,0.00540,0.088,0.000,-0.7303,-0.4521
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01212,0.00860,0.072,0.000,-1.1126,-0.7273
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00814,0.00550,0.092,0.000,-0.7385,-0.4674
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00892,0.00630,0.131,0.000,-0.3799,-0.2335
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01020,0.00715,0.089,0.000,-0.8993,-0.5665
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01162,0.00828,0.074,0.000,-1.0331,-0.6761
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01041,0.00724,0.091,0.000,-0.9083,-0.5823

## FABLE52 (turn 6)

**PRACTICE PASS 7**

## What pass 6 told me

- **Dropping the lateral columns is confirmed on the same images.** Pass 6 shared 242 of its 256 images with pass 3. On them v3 (all four columns) scored 0.861 and v4 (medial columns only) scored 0.9075. I keep medial-only as the base.
- **The medial edge signal is stable across batches.** Pneumonia edge energy in the medial lung cells is about 63% of normal here and about 64% in pass 5, for every filter family. The 15 edge filters are effectively measuring one quantity, so the choice of cells matters much more than the mix of filters.
- **Bias +10.5 overshot on this batch.** Sensitivity was 0.88 and specificity 0.75. Counting the scores between 0.50 and 0.62 in the table, bias +10.0 would have given roughly 0.84 and 0.86 here. On the pass-5 batch, +10.0 gave 0.79 and 0.95. I am settling on +10.25 as a round middle value, which does not affect AUROC.

## This pass: v4 weights unchanged, to finish the baselines

Pass 7 runs on images 754–781 and 0–227, which is nearly the pass-1 and pass-4 batch. That is the only batch where v4 has no score yet. I am sending the same weights (bias +10.25) for two reasons.

- **Every later change can then be judged against v4 on the same images.** The remaining ideas are each worth perhaps 0.01–0.02, which only a paired comparison can show.
- **It gives a three-way comparison on one batch.** v1 (brightness against the outer rows, so the framing cue is included) scored 0.939 and v3 scored 0.881. The v4 figure will show how much of the framing-cue gap the cleaner cell choice has recovered.

## Tests planned for passes 8 onwards, one change per pass

1. **Upper versus lower lung row.** Row 2's medial cells are largely heart, diaphragm dome and stomach bubble, and their content shifts with inspiration and framing. Row 1 is cleaner lung plus hila. I will shift weight towards row 1.
2. **Drop the pixel-scale filters (Laplacian and the 2.5 px Gabors).** They measure sharpness at the single-pixel level, which depends on the detector and on how the original was downsized. That is likely to differ at another hospital. The rib- and vessel-scale filters (Sobel, 4 px and 6 px Gabors) should carry the same signal more robustly, and I will check that the in-hospital cost is nil.
3. **Full weight on the vertical-stripe Gabors (filters 4, 8, 12).** The reason I halved them was shown to be wrong in pass 5.
4. **Sobel x columns.** Full weight on column 2 only (heart into left lung), against equal weight on both medial columns.

## Predicted AUROC

About 0.92 on this batch (range 0.90–0.94). v3 scored 0.881 here and the medial-only change was worth about +0.045 on the pass-3 images.

```python
# readout_v4c.py  (v4 weights unchanged; bias 10.25)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # half as many cells as v3 -> double the weights

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): vertical-stripe one (4) at half weight.
    put(4, -4.0)
    for f in (5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): vertical-stripe one (8) at half weight.
    put(8, -5.0)
    for f in (9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): vertical-stripe one (12) at half weight.
    put(12, -5.0)
    for f in (13, 14, 15):
        put(f, -10.0)

    # ---- Bias: round calibration constant between the values tried in passes 5 and 6.
    bias = 10.25

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 7/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9276 | accuracy 0.8438 | sensitivity 0.8413 | specificity 0.8507
mean P(pneumonia): pneumonia images 0.8228, normal images 0.2551
practice_image_id,label,p_pneumonia
P05368,1,0.5502
P01379,0,0.3962
P01110,0,0.1071
P04289,1,0.2401
P05155,1,0.9808
P05776,1,0.4701
P01743,0,0.5214
P01190,0,0.2996
P04389,1,0.9763
P03861,1,0.8589
P05338,1,0.8812
P02740,1,0.8598
P03241,1,0.9075
P04605,1,0.4209
P03783,1,0.3126
P01107,0,0.2146
P04604,1,0.9458
P05699,1,0.2235
P02496,1,0.1819
P05502,1,0.9984
P00678,0,0.0154
P03021,1,0.9758
P05357,1,0.6516
P05746,1,0.9976
P01914,0,0.1412
P04908,1,0.9595
P04433,1,0.9945
P05168,1,0.9763
P03118,1,0.5930
P03891,1,0.9693
P02974,1,0.3126
P00698,0,0.4525
P01548,0,0.5415
P03352,1,0.9795
P05696,1,0.5753
P02353,1,0.0497
P01763,0,0.0538
P02163,1,0.9444
P00775,0,0.1823
P02179,1,0.9326
P05811,0,0.5002
P04437,1,0.9050
P01654,0,0.2889
P02053,1,0.9024
P03514,1,0.9486
P03434,1,0.9953
P01287,0,0.3716
P03126,1,0.6742
P01915,0,0.2254
P05775,1,0.4527
P05570,1,0.8782
P05057,1,0.9594
P00760,0,0.0987
P04940,1,0.8918
P04256,1,0.7583
P04906,1,0.9703
P03664,1,0.9769
P04954,1,0.8797
P04078,1,0.9513
P05269,1,0.9720
P00952,0,0.0995
P05809,0,0.6249
P04939,1,0.9561
P04495,1,0.9834
P05821,1,0.9921
P01172,0,0.0532
P03015,1,0.9924
P00821,0,0.0078
P01401,0,0.1200
P03024,1,0.9745
P05105,1,0.9162
P01118,0,0.0522
P03846,1,0.9839
P00665,0,0.0061
P05240,1,0.9973
P02183,1,0.9979
P03027,1,0.9798
P01570,0,0.3971
P02533,1,0.3486
P04609,1,0.9121
P04970,1,0.9910
P03860,1,0.1472
P04499,1,0.9941
P03304,1,0.9726
P02531,1,0.3552
P04468,1,0.9681
P02397,1,0.9313
P01128,0,0.6282
P00628,0,0.0200
P02682,1,0.8562
P03858,1,0.8362
P03894,1,0.9579
P05130,1,0.7695
P02273,1,0.9818
P03242,1,0.9492
P04835,1,0.9938
P04814,1,0.9076
P04432,1,0.8432
P03028,1,0.9932
P05226,1,0.7836
P05127,1,0.9554
P04079,1,0.9964
P04955,1,0.7166
P02180,1,0.8746
P04501,1,0.9859
P02504,1,0.6137
P02300,1,0.9076
P04836,1,0.1013
P02743,1,0.7876
P03244,1,0.8776
P04126,1,0.9601
P04443,1,0.8902
P05516,1,0.9533
P03025,1,0.9819
P01360,0,0.0570
P03317,1,0.8332
P02339,1,0.9529
P02973,1,0.9700
P04947,1,0.2973
P00729,0,0.2950
P01931,0,0.2387
P03355,1,0.9515
P04447,1,0.9907
P02554,1,0.9989
P04451,1,0.6915
P03036,1,0.8255
P00862,0,0.2594
P02408,1,0.5211
P05672,1,0.9630
P05738,1,0.9940
P05369,1,0.9973
P03319,1,0.7274
P00816,0,0.0455
P01533,0,0.3183
P01735,0,0.1127
P03639,1,0.9680
P05586,1,0.9963
P00679,0,0.1119
P04490,1,0.9839
P01047,0,0.5186
P02052,1,0.4753
P03026,1,0.9395
P02191,1,0.9978
P05208,1,0.9967
P02797,1,0.9637
P03782,1,0.9757
P00638,0,0.0200
P05808,0,0.8766
P04904,1,0.9689
P02152,1,0.9978
P01972,1,0.9977
P03839,1,0.9592
P03632,1,0.9968
P04483,1,0.9443
P02362,1,0.7761
P02368,1,0.9848
P05807,1,0.9813
P03072,1,0.3537
P03181,1,0.3153
P02272,1,0.9952
P05358,1,0.9413
P01963,1,0.9870
P02207,1,0.9659
P04467,1,0.9698
P02911,1,0.9781
P01109,0,0.1056
P00861,0,0.2221
P03354,1,0.9203
P02033,1,0.8813
P01381,0,0.0072
P00802,0,0.0062
P03294,1,0.9663
P00858,0,0.2924
P04936,1,0.9939
P02777,1,0.9666
P02555,1,0.9982
P02185,1,0.9895
P02080,1,0.9172
P01678,0,0.4930
P01119,0,0.3451
P01032,0,0.1205
P04867,1,0.9854
P00866,0,0.1984
P03929,1,0.5917
P04602,1,0.9735
P03392,1,0.9039
P04128,1,0.3772
P04438,1,0.9838
P05806,1,0.9092
P03269,1,0.9463
P05654,1,0.4405
P05161,1,0.9339
P01388,0,0.0545
P00687,0,0.3802
P01658,0,0.1131
P04907,1,0.9951
P02383,1,0.5781
P02630,1,0.3971
P02752,1,0.9105
P03017,1,0.9732
P01252,0,0.3535
P04309,1,0.8936
P04909,1,0.9957
P01801,0,0.5055
P05408,1,0.9958
P05318,1,0.2954
P03263,1,0.7993
P04260,1,0.9617
P02912,1,0.9965
P04638,1,0.4115
P04158,1,0.9700
P00728,0,0.1169
P04989,1,0.9850
P04449,1,0.6132
P04258,1,0.4329
P03014,1,0.9771
P02681,1,0.9893
P05422,1,0.2371
P02359,1,0.9822
P01707,0,0.5480
P01856,0,0.0072
P05773,1,0.9986
P01978,1,0.9988
P00855,0,0.4611
P04621,1,0.9451
P01023,0,0.2356
P01126,0,0.4235
P03013,1,0.9902
P03533,1,0.9687
P04969,1,0.9410
P01513,0,0.1617
P01950,0,0.9726
P05442,1,0.1005
P05026,1,0.9684
P01444,0,0.3345
P02184,1,0.9677
P03182,1,0.9050
P05375,1,0.9818
P01543,0,0.4014
P02503,1,0.1168
P00746,0,0.1234
P04905,1,0.9832
P04496,1,0.3310
P00797,0,0.0333
P04068,1,0.9944
P01662,0,0.1863
P02776,1,0.6085
P01122,0,0.4465
P03122,1,0.3257
P02392,1,0.1320
P05745,1,0.4181
P01314,0,0.0343
P02270,1,0.9827
P03349,1,0.9542
P01274,0,0.1336
P03034,1,0.9989
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42248,0.33375,0.196,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02935,0.01868,0.076,0.000,-1.2771,-0.7997
2,Sobel y (horizontal edges),0.03707,0.02583,0.067,0.000,-2.0335,-1.2776
3,Laplacian,0.01408,0.00977,0.094,0.000,-1.3062,-0.8681
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00284,0.00218,0.196,0.000,-0.0957,-0.0634
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00362,0.00235,0.091,0.000,-0.2933,-0.1876
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00417,0.00303,0.104,0.000,-0.3201,-0.2104
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00370,0.00244,0.093,0.000,-0.2987,-0.1940
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00845,0.00610,0.151,0.000,-0.3712,-0.2329
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00801,0.00547,0.084,0.000,-0.7292,-0.4612
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01212,0.00860,0.077,0.000,-1.1152,-0.7287
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00808,0.00558,0.092,0.000,-0.7310,-0.4743
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00887,0.00643,0.134,0.000,-0.3764,-0.2387
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01026,0.00724,0.089,0.000,-0.8992,-0.5752
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01162,0.00831,0.077,0.000,-1.0359,-0.6788
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01033,0.00734,0.094,0.000,-0.9013,-0.5896

## FABLE52 (turn 7)

**PRACTICE PASS 8**

## What pass 7 told me

- **v4 now has a baseline on all three batches.** These are the scores every later change will be compared against on (nearly) the same images.

| Batch (image range) | v1 | v3 | v4 (medial only) |
|---|---|---|---|
| A (about 0–241) | 0.939 | 0.881 | 0.928 |
| B (about 242–497) | not run | not run | 0.907 |
| C (about 498–753) | not run | 0.861 | 0.908 |

- **The cleaner cell choice recovered most of the framing-cue gap.** On batch A, v4 is 0.011 below v1, which used the black bars through brightness. v3 was 0.058 below. I do not think 0.011 is worth relying on a cropping habit.
- **Calibration is balanced at bias +10.25.** Sensitivity was 0.84 and specificity 0.85. Summing the contributions, the mean logit is about −1.5 on normal and +2.7 on pneumonia.
- **The medial edge signal is stable.** Pneumonia edge energy is about 64% of normal, as in passes 5 and 6.

## Change for pass 8: shift weight from the lower lung row to the upper one

Everything is as in v4, except that the lung-row weights are multiplied by 1.5 in row 1 and 0.5 in row 2. The bias stays at +10.25.

- **Why row 2 is the less trustworthy row.** In the examples, its medial cells are largely heart, diaphragm dome, liver and stomach bubble. How much of that lands in the row depends on inspiration, the child's size and how the film was cropped. On the wider pneumonia films the chest sits higher in the frame, so row 2 holds more abdomen, which is smooth and has few edges. Part of row 2's "low edge energy on pneumonia" may therefore be framing again.
- **Why row 1 should be cleaner.** Its medial cells hold upper and mid lung, the hila and the upper heart border on nearly every example, whatever the framing.
- **The risk.** Childhood pneumonia is often in the lower lobes or behind the heart, so row 2 may hold real signal that this change discards. That is why I am moving weight (1.5 and 0.5) and not zeroing the row.

## How I will judge it

- Pass 8 runs on images 228–483, which shares 242 of 256 images with batch B, where v4 scored 0.907.
- **Clearly better (about 0.92 or more):** I keep it and may test going further.
- **Within about ±0.01:** I keep v4's equal rows. There is no measured gain, and equal rows cover lower-lobe disease.
- **Clearly worse:** row 2 carries real signal, and I may test the opposite shift.
- **A second read-out from the report.** I know each filter's contribution under equal weights on these images from pass 5. Together with this pass's contributions, that lets me work out the row-1 and row-2 energy for each class separately. That shows which row has the lower pneumonia/normal ratio, and whether the bias needs to move.

## Predicted AUROC

About 0.91 (range 0.88–0.93). I do not have a strong prior on which way this goes.

```python
# readout_v5.py  (v4 with lung-row weights shifted: row 1 x1.5, row 2 x0.5)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    row_gain = {1: 1.5, 2: 0.5}                  # upper lung row emphasised, lower lung row de-emphasised
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # medial-only -> double the per-cell weights (as in v4)

    def put(f, base, cols=medial):
        for r, g in row_gain.items():
            W[f, r, :] = scale * g * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): vertical-stripe one (4) at half weight.
    put(4, -4.0)
    for f in (5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): vertical-stripe one (8) at half weight.
    put(8, -5.0)
    for f in (9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): vertical-stripe one (12) at half weight.
    put(12, -5.0)
    for f in (13, 14, 15):
        put(f, -10.0)

    # ---- Bias: same round calibration constant as v4c.
    bias = 10.25

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 8/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9090 | accuracy 0.8125 | sensitivity 0.7653 | specificity 0.9667
mean P(pneumonia): pneumonia images 0.7478, normal images 0.1313
practice_image_id,label,p_pneumonia
P02454,1,0.0056
P01235,0,0.2760
P05460,1,0.5469
P05121,1,0.9973
P04431,1,0.1804
P05569,1,0.9145
P02954,1,0.9804
P03116,1,0.9901
P05794,1,0.9003
P02396,1,0.9588
P02034,1,0.9685
P02763,1,0.7257
P01686,0,0.0410
P04081,1,0.6460
P01862,0,0.0390
P02953,1,0.9920
P05374,1,0.9900
P00791,0,0.0194
P04440,1,0.0063
P03413,1,0.8661
P05818,1,0.9818
P03083,1,0.3805
P04067,1,0.9738
P04990,1,0.9015
P01635,0,0.0498
P03634,1,0.9918
P03198,1,0.9116
P03303,1,0.9126
P02896,1,0.8374
P01036,0,0.0994
P02571,1,0.0644
P03637,1,0.9504
P01677,0,0.0018
P03859,1,0.3713
P02569,1,0.9551
P04159,1,0.9139
P02584,1,0.9326
P04290,1,0.9859
P03270,1,0.9568
P02873,1,0.7354
P04072,1,0.9526
P02132,1,0.3624
P05469,1,0.0534
P05028,1,0.9866
P03893,1,0.1807
P05587,1,0.4202
P04607,1,0.5434
P05241,1,0.9711
P00701,0,0.1010
P02267,1,0.8079
P02583,1,0.3015
P00661,0,0.0106
P02888,1,0.2546
P02987,1,0.9635
P01294,0,0.4924
P05793,1,0.9957
P03336,1,0.9724
P05239,1,0.9698
P01211,0,0.0151
P03730,1,0.9802
P03322,1,0.8441
P04339,1,0.9729
P02073,1,0.9224
P04452,1,0.9860
P02679,1,0.8835
P01984,1,0.0960
P03271,1,0.2082
P01883,0,0.1295
P04120,1,0.7159
P05126,1,0.9464
P01922,0,0.1671
P04088,1,0.1640
P01474,0,0.0717
P02169,1,0.9603
P01736,0,0.0144
P01783,0,0.3195
P05717,1,0.9808
P04637,1,0.9837
P01997,1,0.0222
P05106,1,0.8413
P01250,0,0.0186
P05125,1,0.9490
P02952,1,0.9669
P03665,1,0.9625
P01206,0,0.0329
P03725,1,0.9766
P01794,0,0.1222
P00620,0,0.1201
P00856,0,0.1123
P01728,0,0.0292
P04868,1,0.9437
P05517,1,0.4633
P01304,0,0.0411
P01479,0,0.0244
P04778,1,0.9851
P02081,1,0.9678
P03845,1,0.9824
P01279,0,0.0076
P04338,1,0.9674
P01313,0,0.2495
P02038,1,0.8984
P04105,1,0.9619
P03320,1,0.9790
P02268,1,0.9912
P04073,1,0.9760
P03438,1,0.9716
P01404,0,0.2568
P03840,1,0.9907
P05616,1,0.4769
P03372,1,0.9313
P05805,1,0.9631
P02095,1,0.9838
P00753,0,0.0141
P04066,1,0.0289
P03857,1,0.9765
P04341,1,0.2806
P03223,1,0.3966
P00639,0,0.1116
P01483,0,0.0844
P02784,1,0.9754
P04082,1,0.3818
P01821,0,0.0339
P04505,1,0.4296
P02556,1,0.0737
P05029,1,0.9957
P04834,1,0.9515
P04816,1,0.6924
P05304,1,0.9861
P02100,1,0.9953
P04952,1,0.8891
P02842,1,0.5692
P05494,1,0.9454
P02874,1,0.9110
P05737,1,0.9869
P04606,1,0.9547
P04257,1,0.8536
P05634,1,0.9953
P01028,0,0.1219
P04209,1,0.9120
P04815,1,0.9282
P03022,1,0.9852
P03295,1,0.9769
P04497,1,0.9932
P01342,0,0.0518
P03849,1,0.4413
P05209,1,0.9516
P00745,0,0.0811
P01035,0,0.2951
P02561,1,0.5929
P01422,0,0.1897
P02364,1,0.0035
P04938,1,0.9572
P05242,1,0.9814
P03316,1,0.8755
P05548,1,0.7737
P02913,1,0.9543
P03121,1,0.6557
P05030,1,0.9808
P01502,0,0.3030
P01300,0,0.1199
P00663,0,0.1136
P02916,1,0.9660
P05412,1,0.9937
P02645,1,0.9776
P04991,1,0.8342
P04311,1,0.1230
P01819,0,0.0343
P04259,1,0.7412
P02988,1,0.0073
P03856,1,0.9395
P01611,0,0.2697
P00946,0,0.0263
P00770,0,0.0098
P05612,1,0.9712
P05243,1,0.9942
P01258,0,0.1181
P04127,1,0.9790
P04968,1,0.9865
P05585,1,0.0107
P02181,1,0.8251
P05160,1,0.1364
P00954,0,0.1639
P03245,1,0.1628
P01013,0,0.1806
P04125,1,0.9125
P02369,1,0.4743
P03638,1,0.9587
P02384,1,0.0366
P05518,1,0.9847
P03848,1,0.0381
P02026,1,0.9069
P03196,1,0.6459
P04070,1,0.9458
P03779,1,0.0894
P01690,0,0.0044
P00803,0,0.0096
P04064,1,0.4417
P05128,1,0.9074
P04951,1,0.7053
P02570,1,0.1486
P04157,1,0.9958
P04279,1,0.9280
P05059,1,0.4574
P01681,0,0.1570
P01403,0,0.2568
P01615,0,0.1011
P02898,1,0.8473
P01010,0,0.7159
P04953,1,0.8742
P02619,1,0.8669
P05554,1,0.9884
P04779,1,0.1621
P02917,1,0.0165
P03669,1,0.9973
P03636,1,0.9900
P02680,1,0.9589
P03371,1,0.8926
P04069,1,0.9847
P03728,1,0.9467
P01660,0,0.0651
P00863,0,0.1467
P04435,1,0.9256
P05245,1,0.7466
P04210,1,0.6147
P03023,1,0.9475
P03847,1,0.9322
P05583,1,0.3435
P02074,1,0.8566
P04207,1,0.9150
P02644,1,0.9777
P01117,0,0.2244
P02512,1,0.9854
P04448,1,0.9388
P02965,1,0.0670
P04233,1,0.8166
P00648,0,0.5205
P05819,1,0.6748
P03453,1,0.9780
P03726,1,0.9259
P04608,1,0.0658
P04280,1,0.9667
P05210,1,0.3046
P00654,0,0.2098
P01522,0,0.0117
P04445,1,0.9944
P03663,1,0.9961
P01490,0,0.1875
P05207,1,0.0806
P03114,1,0.5834
P05251,1,0.9817
P00747,0,0.0813
P05356,1,0.9860
P03729,1,0.0492
P02494,1,0.9987
P02532,1,0.9865
P03781,1,0.9826
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42048,0.33257,0.206,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02987,0.01908,0.069,0.000,-1.3589,-0.8711
2,Sobel y (horizontal edges),0.03775,0.02620,0.073,0.000,-2.2550,-1.4354
3,Laplacian,0.01435,0.00977,0.073,0.000,-1.4094,-0.9417
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00218,0.176,0.000,-0.1003,-0.0677
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00365,0.00235,0.076,0.000,-0.3106,-0.1998
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00425,0.00313,0.097,0.000,-0.3491,-0.2360
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00380,0.00244,0.077,0.000,-0.3235,-0.2105
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00867,0.00615,0.124,0.000,-0.3945,-0.2516
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00808,0.00551,0.080,0.000,-0.7708,-0.5024
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01223,0.00873,0.076,0.000,-1.2061,-0.8122
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00827,0.00563,0.080,0.000,-0.8009,-0.5228
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00907,0.00648,0.109,0.000,-0.4019,-0.2600
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00730,0.083,0.000,-0.9509,-0.6316
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00840,0.074,0.000,-1.1182,-0.7564
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01054,0.00741,0.081,0.000,-0.9841,-0.6520

## FABLE52 (turn 8)

**PRACTICE PASS 9**

## What pass 8 told me

- **The row shift did not help, so I am reverting it.** On nearly the same images, v4 (equal rows) scored 0.907 and v5 (row 1 × 1.5, row 2 × 0.5) scored 0.909. That is inside the ±0.01 band I set beforehand, so the lung rows go back to equal weight.
- **My suspicion of row 2 was not supported.** Combining this pass's contributions with pass 5's gives a rough split by row, summed over all edge filters (14 of the 256 images differ between the two passes).

| Medial cells | Normal | Pneumonia | Ratio | Class gap (logits) |
|---|---|---|---|---|
| Row 1 (upper lung) | about 6.7 | about 4.5 | 0.67 | about 2.2 |
| Row 2 (lower lung) | about 5.4 | about 3.3 | 0.62 | about 2.1 |

- **Both rows separate the classes about equally.** I cannot tell whether row 2's slightly lower ratio is lower-lobe disease or more abdomen in the frame. Equal weight is the neutral choice and keeps lower-lobe pneumonia covered.
- **The lopsided result was a side effect.** Sensitivity was 0.77 and specificity 0.97 because up-weighting the higher-energy row shifted every logit down by about 0.6. That goes away with the revert.

## Change for pass 9: drop the pixel-scale filters

Everything is as in v4 (medial columns, equal lung rows, bias +10.25), with one change.

- **Removed:** the Laplacian (filter 3) and the four 2.5 px Gabors (filters 4–7), set to weight 0.
- **Rescaled:** the remaining filters (the two Sobels and the 4 px and 6 px Gabors) are multiplied by 1.25. From the pass-6 contributions, that restores the same total on both classes (about −11.8 on normal and −7.5 on pneumonia), so the bias does not need to move.

**Why.** These five filters respond to detail one or two pixels wide. At 224 px that depends mainly on the detector, the original resolution and how the film was downsized, more than on the lungs. Those are the things most likely to differ at another hospital. The rib- and vessel-scale filters measure the same class signal: every filter family shows the same pneumonia/normal ratio of about 0.64 in the medial cells. So removing the pixel-scale filters should cost little here and remove a dependence on acquisition sharpness.

**The risk.** Fifteen filters measuring one quantity also average out noise. Going down to ten may make the score slightly noisier.

## How I will judge it

- Pass 9 runs on images 484–739, which shares 242 of 256 images with the batch where v4 scored 0.9075.
- **Equal or better (about 0.90 or more):** I adopt it. This is a judgement call: the practice images are all from one hospital and cannot show the robustness benefit, so the only thing I can check is that the change costs nothing here.
- **Clearly lower (below about 0.895):** the fine filters add independent information, and I restore them.

## Remaining tests, on the batches with v4 baselines

1. Full weight on the vertical-stripe Gabors (filters 8 and 12; filter 4 as well if the fine filters stay).
2. Sobel x columns: column 2 only (heart into left lung), against equal weight on both medial columns.

## Predicted AUROC

About 0.905 (range 0.89–0.92). I expect no real change from v4.

```python
# readout_v6.py  (v4 with equal lung rows; pixel-scale filters 3-7 dropped, remaining filters x1.25)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields, equal weight
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0 * 1.25                           # medial-only (x2) and compensation for dropped fine filters (x1.25)

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filters 3-7: Laplacian and 2.5 px Gabors. Not used (pixel-scale sharpness is acquisition-dependent).

    # ---- Medium Gabors (4 px): vertical-stripe one (8) at half weight.
    put(8, -5.0)
    for f in (9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): vertical-stripe one (12) at half weight.
    put(12, -5.0)
    for f in (13, 14, 15):
        put(f, -10.0)

    # ---- Bias: same round calibration constant as v4c.
    bias = 10.25

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 9/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9055 | accuracy 0.8516 | sensitivity 0.8525 | specificity 0.8493
mean P(pneumonia): pneumonia images 0.8230, normal images 0.2581
practice_image_id,label,p_pneumonia
P02407,1,0.9983
P03370,1,0.8578
P05635,1,0.9477
P02509,1,0.0608
P03350,1,0.9983
P02076,1,0.9210
P05810,0,0.7825
P02778,1,0.8885
P03458,1,0.9814
P03068,1,0.8996
P01396,0,0.0213
P01145,0,0.0646
P05774,1,0.9891
P00695,0,0.0951
P04080,1,0.8597
P03662,1,0.9834
P05718,1,0.8756
P05642,1,0.9279
P01675,0,0.0494
P05740,1,0.5468
P02182,1,0.6042
P03115,1,0.0616
P04160,1,0.9412
P04387,1,0.9685
P03495,1,0.9286
P04430,1,0.9868
P04489,1,0.9876
P01928,0,0.0607
P01903,0,0.0006
P01685,0,0.1417
P01303,0,0.1935
P00718,0,0.3897
P04427,1,0.9150
P02816,1,0.7627
P03855,1,0.4285
P04071,1,0.9795
P05166,1,0.9281
P03272,1,0.9613
P04488,1,0.9930
P01236,0,0.2966
P03393,1,0.9056
P01170,0,0.0284
P05056,1,0.9953
P05224,1,0.9848
P03318,1,0.9940
P04446,1,0.9862
P04444,1,0.9623
P05380,1,0.9943
P02781,1,0.9946
P03016,1,0.9622
P01059,0,0.0215
P04123,1,0.0394
P04091,1,0.9827
P02914,1,0.8872
P02079,1,0.9382
P05525,1,0.9603
P01550,0,0.2683
P02550,1,0.9790
P00768,0,0.0101
P01373,0,0.2963
P04090,1,0.9953
P04910,1,0.9280
P05725,1,0.9669
P01769,0,0.0176
P01692,0,0.0187
P02955,1,0.9821
P03086,1,0.9855
P04502,1,0.9943
P05167,1,0.4034
P05107,1,0.9225
P05804,1,0.9298
P01867,0,0.1712
P01498,0,0.1032
P03631,1,0.9912
P05032,1,0.7879
P02358,1,0.9660
P05225,1,0.9816
P02551,1,0.9691
P05580,1,0.9942
P05058,1,0.9950
P02164,1,0.0670
P00789,0,0.0250
P01198,0,0.6194
P00854,0,0.7158
P02915,1,0.9816
P01021,0,0.1764
P05641,1,0.9903
P01962,1,0.9952
P03373,1,0.9940
P04491,1,0.7021
P03222,1,0.9358
P02558,1,0.5218
P01111,0,0.6662
P03199,1,0.9057
P04340,1,0.9783
P04482,1,0.9794
P04310,1,0.9826
P05120,1,0.9948
P05027,1,0.9919
P05653,1,0.5048
P02068,1,0.8686
P04292,1,0.9681
P04988,1,0.9919
P03351,1,0.9858
P01508,0,0.9156
P02037,1,0.9979
P05252,1,0.9977
P05031,1,0.4312
P05159,1,0.8186
P05421,1,0.9810
P02178,1,0.9160
P01046,0,0.4632
P00749,0,0.0602
P03117,1,0.8081
P02067,1,0.9934
P01461,0,0.5905
P02972,1,0.9945
P01334,0,0.2110
P01689,0,0.2004
P01998,1,0.9364
P03454,1,0.7555
P04426,1,0.1632
P02476,1,0.9829
P05060,1,0.8889
P04500,1,0.9798
P04869,1,0.8493
P04208,1,0.0359
P02548,1,0.2188
P03780,1,0.8609
P02796,1,0.7080
P01399,0,0.1487
P04089,1,0.9890
P02131,1,0.0881
P04504,1,0.9177
P03542,1,0.9824
P01382,0,0.2600
P03727,1,0.9856
P00751,0,0.1330
P01326,0,0.1595
P01566,0,0.1279
P01603,0,0.0104
P04232,1,0.9928
P04837,1,0.9948
P03670,1,0.9903
P04603,1,0.9815
P01512,0,0.2012
P02365,1,0.3003
P02782,1,0.7201
P05270,1,0.9777
P02271,1,0.9983
P03635,1,0.9861
P03305,1,0.9711
P04623,1,0.8213
P00734,0,0.4256
P02798,1,0.9905
P02557,1,0.0113
P02398,1,0.1960
P02101,1,0.9199
P01238,0,0.0126
P04124,1,0.9852
P04946,1,0.2747
P02508,1,0.9995
P02540,1,0.9986
P04498,1,0.9765
P05537,1,0.9966
P03534,1,0.9765
P01817,0,0.0368
P03048,1,0.9046
P05823,1,0.6074
P05739,1,0.9973
P02477,1,0.2616
P05555,1,0.5921
P01804,0,0.4446
P00776,0,0.1670
P01141,0,0.0682
P02631,1,0.4986
P00684,0,0.0013
P00853,0,0.4893
P01176,0,0.0047
P00798,0,0.2700
P01005,0,0.6409
P00840,0,0.1782
P03315,1,0.9979
P04436,1,0.9868
P02027,1,0.7807
P01564,0,0.4917
P04503,1,0.9983
P01402,0,0.2081
P04450,1,0.9699
P01254,0,0.2822
P03087,1,0.9884
P01467,0,0.9901
P00748,0,0.0319
P05165,1,0.0658
P04429,1,0.9775
P03047,1,0.9802
P04119,1,0.7612
P03120,1,0.8940
P01971,1,0.9954
P03035,1,0.4796
P04428,1,0.9713
P04639,1,0.6691
P03129,1,0.8764
P02553,1,0.9282
P02360,1,0.8285
P04622,1,0.0740
P01941,0,0.9770
P01243,0,0.2224
P05673,1,0.9893
P05584,1,0.8164
P01698,0,0.1129
P04487,1,0.9796
P02620,1,0.4117
P04434,1,0.9868
P03069,1,0.3966
P02124,1,0.9971
P05055,1,0.9920
P01542,0,0.0864
P01800,0,0.1521
P01471,0,0.1256
P05615,1,0.9941
P00857,0,0.2839
P02783,1,0.8050
P01973,1,0.9182
P01171,0,0.0684
P04937,1,0.9953
P04439,1,0.9079
P04777,1,0.9930
P03243,1,0.5773
P01218,0,0.0731
P01150,0,0.0031
P03374,1,0.9840
P01390,0,0.4638
P02552,1,0.9871
P00977,0,0.6038
P02779,1,0.4539
P02361,1,0.0382
P05590,1,0.9927
P03516,1,0.9964
P00852,0,0.2142
P04833,1,0.9766
P03180,1,0.9419
P02897,1,0.8769
P02455,1,0.3675
P03892,1,0.9210
P04388,1,0.9924
P00874,0,0.3326
P05558,1,0.7781
P01454,0,0.8267
P00761,0,0.4340
P01805,0,0.3876
P03668,1,0.3125
P04104,1,0.9018
P05129,1,0.9775
P01586,0,0.0121
P02208,1,0.0455
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41930,0.33774,0.210,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02961,0.01867,0.084,0.000,-1.6039,-0.9911
2,Sobel y (horizontal edges),0.03642,0.02604,0.093,0.000,-2.5408,-1.6018
3,Laplacian,0.01409,0.00971,0.096,0.000,+0.0000,+0.0000
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00287,0.00215,0.193,0.000,+0.0000,+0.0000
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00358,0.00232,0.097,0.000,+0.0000,+0.0000
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00413,0.00308,0.106,0.000,+0.0000,+0.0000
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00372,0.00241,0.100,0.000,+0.0000,+0.0000
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00851,0.00601,0.154,0.000,-0.4716,-0.2846
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00794,0.00545,0.094,0.000,-0.9165,-0.5650
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01215,0.00868,0.075,0.000,-1.3994,-0.9082
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00815,0.00555,0.098,0.000,-0.9277,-0.5866
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00893,0.00635,0.138,0.000,-0.4768,-0.2925
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01022,0.00723,0.097,0.000,-1.1291,-0.7074
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01165,0.00836,0.078,0.000,-1.2992,-0.8442
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01043,0.00731,0.098,0.000,-1.1416,-0.7296

## FABLE52 (turn 9)

**PRACTICE PASS 10**

## What pass 9 told me

- **Dropping the pixel-scale filters did not help, so I am reverting it.** On nearly the same images, v4 scored 0.9075 and v6 scored 0.9055. That is a difference of −0.002, which is no measurable change.
- **I am correcting the adoption rule I set last time.** I said I would adopt the change if it "cost nothing", but your rule is to keep a change only if it helps on the practice results. My reason for the change was robustness at another hospital. The practice images all come from one hospital and cannot test that, so it remains an untested belief. The Laplacian and the 2.5 px Gabors go back in.
- **The fine filters are redundant here, not harmful.** Ten filters carried the same signal as fifteen: pneumonia edge energy in the medial lung cells was 63% of normal, as before. Sensitivity and specificity were both 0.85.

## State of the design

The base is v4 again: edge filters only, the two medial columns of the two lung rows, all weights negative, bias +10.25. Its same-image baselines are 0.928, 0.907 and 0.908 on the three batches.

Two details of v4 were never tested on their own. Both entered in pass 2, bundled with the brightness change:

1. The half weight on the vertical-stripe Gabors (filters 4, 8 and 12).
2. The Sobel x column pattern (half weight in column 1, full weight in column 2).

## Change for pass 10: full weight on the vertical-stripe Gabors

- **Filters 4, 8 and 12:** restored to the same weight as the other Gabors of their wavelength (−8, −10 and −10 before the medial doubling).
- **Bias:** +10.25 to +11.0. From the pass-7 contributions, doubling these three filters adds about −0.84 to the normal logit and −0.54 to the pneumonia logit, so a round +0.75 keeps the decision point where it was.
- **Everything else:** as in v4.

**Why.** I halved these filters because their whole-image separation was the weakest, and I attributed that to the spine and mediastinal borders. Pass 5 showed that was wrong: in the medial lung cells their pneumonia/normal ratio is 0.62–0.65, like every other filter. The weak whole-image figure came from cells I no longer use. So the halving has no evidence and no remaining rationale.

## How I will judge it

- Pass 10 runs on images 740–781 and 0–213, which shares 242 of 256 images with pass 7, where v4 scored 0.9276.
- **Within about ±0.01 or better:** I keep the uniform weights. Here the halving is the untested change that has to earn its place, and uniform weights are the simpler design.
- **Clearly worse (below about 0.915):** the halving was doing something useful after all, and I restore it.

I expect no real change. These three filters carry about 7% of the class gap, and they measure the same quantity as the other twelve.

## After this

One more test: Sobel x with equal weight on both medial columns. Then I will submit FINAL unless something unexpected shows up. The design has converged on one measurement, edge energy in the medial lung cells, and the remaining adjustments are within the noise of a 256-image batch.

## Predicted AUROC

About 0.928 (range 0.915–0.94).

```python
# readout_v7.py  (v4 with the vertical-stripe Gabors 4, 8, 12 restored to full weight; bias 11.0)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields, equal weight
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # medial-only -> double the per-cell weights (as in v4)

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): all four orientations at the same weight.
    for f in (4, 5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): all four orientations at the same weight.
    for f in (8, 9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): all four orientations at the same weight.
    for f in (12, 13, 14, 15):
        put(f, -10.0)

    # ---- Bias: v4c's 10.25 plus a round 0.75 to offset the extra edge weight on filters 4, 8, 12.
    bias = 11.0

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 10/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9278 | accuracy 0.8516 | sensitivity 0.8586 | specificity 0.8308
mean P(pneumonia): pneumonia images 0.8412, normal images 0.2631
practice_image_id,label,p_pneumonia
P05407,1,0.9630
P04336,1,0.9726
P04337,1,0.9859
P04950,1,0.9021
P05244,1,0.9991
P02391,1,0.9974
P02549,1,0.0613
P03353,1,0.9904
P01558,0,0.3710
P05054,1,0.9939
P01773,0,0.5296
P01257,0,0.2368
P03633,1,0.9602
P03383,1,0.7759
P05368,1,0.5579
P01379,0,0.4036
P01110,0,0.0965
P04289,1,0.2339
P05155,1,0.9864
P05776,1,0.4881
P01743,0,0.5265
P01190,0,0.2918
P04389,1,0.9826
P03861,1,0.9005
P05338,1,0.9017
P02740,1,0.8716
P03241,1,0.9206
P04605,1,0.4164
P03783,1,0.3000
P01107,0,0.2028
P04604,1,0.9564
P05699,1,0.2255
P02496,1,0.1590
P05502,1,0.9990
P00678,0,0.0122
P03021,1,0.9819
P05357,1,0.6988
P05746,1,0.9985
P01914,0,0.1358
P04908,1,0.9661
P04433,1,0.9965
P05168,1,0.9827
P03118,1,0.5843
P03891,1,0.9757
P02974,1,0.3011
P00698,0,0.4644
P01548,0,0.5668
P03352,1,0.9851
P05696,1,0.5908
P02353,1,0.0397
P01763,0,0.0450
P02163,1,0.9569
P00775,0,0.1605
P02179,1,0.9466
P05811,0,0.5215
P04437,1,0.9203
P01654,0,0.2647
P02053,1,0.9167
P03514,1,0.9580
P03434,1,0.9968
P01287,0,0.3739
P03126,1,0.6928
P01915,0,0.2170
P05775,1,0.4602
P05570,1,0.8993
P05057,1,0.9684
P00760,0,0.0882
P04940,1,0.9093
P04256,1,0.7729
P04906,1,0.9757
P03664,1,0.9822
P04954,1,0.8988
P04078,1,0.9693
P05269,1,0.9784
P00952,0,0.0828
P05809,0,0.6498
P04939,1,0.9658
P04495,1,0.9881
P05821,1,0.9943
P01172,0,0.0430
P03015,1,0.9948
P00821,0,0.0057
P01401,0,0.1117
P03024,1,0.9809
P05105,1,0.9273
P01118,0,0.0438
P03846,1,0.9885
P00665,0,0.0045
P05240,1,0.9982
P02183,1,0.9987
P03027,1,0.9851
P01570,0,0.3676
P02533,1,0.3237
P04609,1,0.9250
P04970,1,0.9933
P03860,1,0.1354
P04499,1,0.9962
P03304,1,0.9792
P02531,1,0.3306
P04468,1,0.9745
P02397,1,0.9461
P01128,0,0.6348
P00628,0,0.0150
P02682,1,0.8787
P03858,1,0.8564
P03894,1,0.9654
P05130,1,0.7915
P02273,1,0.9869
P03242,1,0.9599
P04835,1,0.9958
P04814,1,0.9202
P04432,1,0.8669
P03028,1,0.9953
P05226,1,0.8355
P05127,1,0.9642
P04079,1,0.9975
P04955,1,0.7400
P02180,1,0.8743
P04501,1,0.9895
P02504,1,0.6265
P02300,1,0.9244
P04836,1,0.0843
P02743,1,0.8084
P03244,1,0.8906
P04126,1,0.9679
P04443,1,0.9001
P05516,1,0.9624
P03025,1,0.9865
P01360,0,0.0474
P03317,1,0.8588
P02339,1,0.9643
P02973,1,0.9770
P04947,1,0.3351
P00729,0,0.2791
P01931,0,0.2324
P03355,1,0.9628
P04447,1,0.9934
P02554,1,0.9993
P04451,1,0.7033
P03036,1,0.8227
P00862,0,0.2377
P02408,1,0.5169
P05672,1,0.9738
P05738,1,0.9958
P05369,1,0.9982
P03319,1,0.7880
P00816,0,0.0383
P01533,0,0.3025
P01735,0,0.0971
P03639,1,0.9756
P05586,1,0.9976
P00679,0,0.1027
P04490,1,0.9876
P01047,0,0.5262
P02052,1,0.4739
P03026,1,0.9520
P02191,1,0.9986
P05208,1,0.9979
P02797,1,0.9704
P03782,1,0.9818
P00638,0,0.0157
P05808,0,0.8984
P04904,1,0.9745
P02152,1,0.9986
P01972,1,0.9985
P03839,1,0.9684
P03632,1,0.9979
P04483,1,0.9567
P02362,1,0.7988
P02368,1,0.9890
P05807,1,0.9867
P03072,1,0.3363
P03181,1,0.3024
P02272,1,0.9967
P05358,1,0.9520
P01963,1,0.9905
P02207,1,0.9737
P04467,1,0.9761
P02911,1,0.9834
P01109,0,0.0957
P00861,0,0.2089
P03354,1,0.9365
P02033,1,0.8927
P01381,0,0.0046
P00802,0,0.0042
P03294,1,0.9729
P00858,0,0.2798
P04936,1,0.9959
P02777,1,0.9740
P02555,1,0.9989
P02185,1,0.9924
P02080,1,0.9312
P01678,0,0.4923
P01119,0,0.3353
P01032,0,0.1080
P04867,1,0.9888
P00866,0,0.1917
P03929,1,0.6113
P04602,1,0.9795
P03392,1,0.9217
P04128,1,0.3770
P04438,1,0.9882
P05806,1,0.9298
P03269,1,0.9552
P05654,1,0.4697
P05161,1,0.9440
P01388,0,0.0448
P00687,0,0.3759
P01658,0,0.1009
P04907,1,0.9966
P02383,1,0.5890
P02630,1,0.3886
P02752,1,0.9240
P03017,1,0.9800
P01252,0,0.3427
P04309,1,0.9073
P04909,1,0.9971
P01801,0,0.5028
P05408,1,0.9972
P05318,1,0.2889
P03263,1,0.8235
P04260,1,0.9688
P02912,1,0.9976
P04638,1,0.4025
P04158,1,0.9767
P00728,0,0.1038
P04989,1,0.9886
P04449,1,0.6086
P04258,1,0.4310
P03014,1,0.9834
P02681,1,0.9926
P05422,1,0.2756
P02359,1,0.9864
P01707,0,0.5632
P01856,0,0.0049
P05773,1,0.9992
P01978,1,0.9993
P00855,0,0.4799
P04621,1,0.9577
P01023,0,0.2198
P01126,0,0.4239
P03013,1,0.9931
P03533,1,0.9759
P04969,1,0.9513
P01513,0,0.1471
P01950,0,0.9793
P05442,1,0.0876
P05026,1,0.9734
P01444,0,0.3285
P02184,1,0.9753
P03182,1,0.9163
P05375,1,0.9863
P01543,0,0.4065
P02503,1,0.0988
P00746,0,0.1112
P04905,1,0.9873
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42132,0.33109,0.193,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02902,0.01851,0.074,0.000,-1.2688,-0.7919
2,Sobel y (horizontal edges),0.03678,0.02557,0.063,0.000,-2.0180,-1.2686
3,Laplacian,0.01393,0.00968,0.091,0.000,-1.2986,-0.8607
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00282,0.00217,0.204,0.000,-0.1899,-0.1254
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00357,0.00232,0.090,0.000,-0.2915,-0.1858
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00415,0.00301,0.100,0.000,-0.3169,-0.2090
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00367,0.00241,0.090,0.000,-0.2979,-0.1918
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00837,0.00607,0.152,0.000,-0.7360,-0.4600
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00793,0.00542,0.081,0.000,-0.7230,-0.4566
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01202,0.00851,0.072,0.000,-1.1054,-0.7220
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00800,0.00553,0.087,0.000,-0.7274,-0.4687
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00879,0.00639,0.132,0.000,-0.7465,-0.4719
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01017,0.00718,0.084,0.000,-0.8908,-0.5696
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01153,0.00822,0.072,0.000,-1.0267,-0.6722
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01024,0.00727,0.090,0.000,-0.8955,-0.5830

## FABLE52 (turn 10)

**PRACTICE PASS 11**

## What pass 10 told me

- **Restoring full weight on the vertical-stripe Gabors made no measurable difference.** On nearly the same images, v4 scored 0.9276 and v7 scored 0.9278.
- **I keep the uniform weights, as I said I would before the pass.** The halving entered in pass 2 bundled with another change, its rationale was disproved in pass 5, and it has now shown no benefit of its own. This is a choice for the simpler design, not a measured gain.
- **Calibration is still balanced.** Sensitivity was 0.86 and specificity 0.83 at bias +11.0. Summing the contributions, the mean logit is about −1.5 on normal and +3.0 on pneumonia.
- **The signal is unchanged.** Pneumonia edge energy in the medial lung cells is 64% of normal.

## Change for pass 11: Sobel x at equal weight on both medial columns

This is the last untested detail carried over from pass 1.

- **Sobel x (filter 1):** column 1 goes from half weight to full weight, so both medial columns have the same weight.
- **Bias:** +11.0 to +11.35. If the two columns hold similar Sobel-x energy, column 1 currently supplies about a third of the filter's contribution. Doubling it would then add about −0.42 on normal and −0.26 on pneumonia, and +0.35 offsets the midpoint. This is an estimate and does not affect AUROC.
- **Everything else:** as in v7.

**Why it might help.** I gave column 2 full weight because, after the ReLU, Sobel x fires where the left side is brighter than the right, which is the heart border running into the left lung. But column 1 holds the medial right lung. There the same filter picks up the right-hand edge of every rib and vessel and the spine-to-lung transition. Those are washed out by haze in the same way.

**Why it might not.** Column 1 also holds the spine and the right paratracheal stripe, which are sharp whether or not the lungs are diseased.

## How I will judge it

- Pass 11 runs on images 214–469, which shares 228 of 256 images with pass 5, where v4 scored 0.907. Pass 10 showed that v7 and v4 are interchangeable.
- **Clearly better (about 0.917 or more):** I adopt equal columns.
- **Anything less:** I keep v7's pattern. Unlike the Gabor halving, the Sobel x pattern has an anatomical rationale that nothing has contradicted, so the change has to earn its place.
- **A diagnostic either way.** Comparing this pass's Sobel x contribution with pass 5's on the shared images gives the column-1 energy for each class, and so shows which column has the lower pneumonia/normal ratio.

## After this

I will submit FINAL with whichever Sobel x pattern wins. Every remaining idea is within the noise of a 256-image batch, and further passes would be tuning to that noise.

## Predicted AUROC

About 0.907 (range 0.895–0.92). I expect no real change.

```python
# readout_v8.py  (v7 with Sobel x at equal weight on both medial columns; bias 11.35)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields, equal weight
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # medial-only -> double the per-cell weights (as in v4)

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Both medial columns at equal weight (the change under test).
    put(1, -6.0)

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): all four orientations at the same weight.
    for f in (4, 5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): all four orientations at the same weight.
    for f in (8, 9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): all four orientations at the same weight.
    for f in (12, 13, 14, 15):
        put(f, -10.0)

    # ---- Bias: v7's 11.0 plus 0.35 to offset the extra Sobel-x weight in column 1.
    bias = 11.35

    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 11/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9076 | accuracy 0.8477 | sensitivity 0.8256 | specificity 0.9180
mean P(pneumonia): pneumonia images 0.7962, normal images 0.1970
practice_image_id,label,p_pneumonia
P04496,1,0.3543
P00797,0,0.0274
P04068,1,0.9970
P01662,0,0.1730
P02776,1,0.6324
P01122,0,0.4576
P03122,1,0.3791
P02392,1,0.1088
P05745,1,0.4034
P01314,0,0.0249
P02270,1,0.9886
P03349,1,0.9683
P01274,0,0.1269
P03034,1,0.9995
P02454,1,0.0086
P01235,0,0.4463
P05460,1,0.7051
P05121,1,0.9992
P04431,1,0.3675
P05569,1,0.9578
P02954,1,0.9830
P03116,1,0.9968
P05794,1,0.9393
P02396,1,0.9830
P02034,1,0.9853
P02763,1,0.9068
P01686,0,0.0772
P04081,1,0.6288
P01862,0,0.0759
P02953,1,0.9974
P05374,1,0.9973
P00791,0,0.0416
P04440,1,0.0218
P03413,1,0.9347
P05818,1,0.9919
P03083,1,0.5042
P04067,1,0.9905
P04990,1,0.9711
P01635,0,0.0580
P03634,1,0.9975
P03198,1,0.9503
P03303,1,0.9610
P02896,1,0.9596
P01036,0,0.2205
P02571,1,0.0587
P03637,1,0.9817
P01677,0,0.0023
P03859,1,0.4276
P02569,1,0.9619
P04159,1,0.9763
P02584,1,0.9749
P04290,1,0.9972
P03270,1,0.9769
P02873,1,0.8556
P04072,1,0.9829
P02132,1,0.5627
P05469,1,0.0723
P05028,1,0.9956
P03893,1,0.3311
P05587,1,0.7054
P04607,1,0.6471
P05241,1,0.9881
P00701,0,0.1529
P02267,1,0.8266
P02583,1,0.5061
P00661,0,0.0150
P02888,1,0.4382
P02987,1,0.9827
P01294,0,0.5288
P05793,1,0.9985
P03336,1,0.9835
P05239,1,0.9848
P01211,0,0.0208
P03730,1,0.9807
P03322,1,0.9620
P04339,1,0.9937
P02073,1,0.9725
P04452,1,0.9960
P02679,1,0.9740
P01984,1,0.1589
P03271,1,0.1929
P01883,0,0.1471
P04120,1,0.8534
P05126,1,0.9853
P01922,0,0.2384
P04088,1,0.2363
P01474,0,0.0925
P02169,1,0.9758
P01736,0,0.0252
P01783,0,0.5135
P05717,1,0.9931
P04637,1,0.9955
P01997,1,0.0270
P05106,1,0.9413
P01250,0,0.0267
P05125,1,0.9810
P02952,1,0.9890
P03665,1,0.9856
P01206,0,0.0601
P03725,1,0.9933
P01794,0,0.1622
P00620,0,0.2280
P00856,0,0.2417
P01728,0,0.0530
P04868,1,0.9750
P05517,1,0.5410
P01304,0,0.0796
P01479,0,0.0646
P04778,1,0.9951
P02081,1,0.9884
P03845,1,0.9946
P01279,0,0.0196
P04338,1,0.9903
P01313,0,0.3904
P02038,1,0.9085
P04105,1,0.9902
P03320,1,0.9936
P02268,1,0.9965
P04073,1,0.9850
P03438,1,0.9920
P01404,0,0.5004
P03840,1,0.9972
P05616,1,0.6253
P03372,1,0.9447
P05805,1,0.9885
P02095,1,0.9955
P00753,0,0.0227
P04066,1,0.0322
P03857,1,0.9930
P04341,1,0.4306
P03223,1,0.4489
P00639,0,0.1735
P01483,0,0.1526
P02784,1,0.9861
P04082,1,0.5594
P01821,0,0.1079
P04505,1,0.5872
P02556,1,0.1148
P05029,1,0.9988
P04834,1,0.9753
P04816,1,0.8940
P05304,1,0.9945
P02100,1,0.9984
P04952,1,0.9498
P02842,1,0.6667
P05494,1,0.9770
P02874,1,0.9714
P05737,1,0.9943
P04606,1,0.9813
P04257,1,0.9593
P05634,1,0.9975
P01028,0,0.1801
P04209,1,0.9544
P04815,1,0.9676
P03022,1,0.9914
P03295,1,0.9898
P04497,1,0.9974
P01342,0,0.0559
P03849,1,0.7877
P05209,1,0.9876
P00745,0,0.1190
P01035,0,0.4891
P02561,1,0.7139
P01422,0,0.2823
P02364,1,0.0039
P04938,1,0.9858
P05242,1,0.9930
P03316,1,0.9791
P05548,1,0.9119
P02913,1,0.9870
P03121,1,0.9083
P05030,1,0.9940
P01502,0,0.4751
P01300,0,0.1533
P00663,0,0.1800
P02916,1,0.9885
P05412,1,0.9979
P02645,1,0.9927
P04991,1,0.9086
P04311,1,0.1022
P01819,0,0.0570
P04259,1,0.8843
P02988,1,0.0091
P03856,1,0.9818
P01611,0,0.4010
P00946,0,0.0659
P00770,0,0.0143
P05612,1,0.9906
P05243,1,0.9979
P01258,0,0.1827
P04127,1,0.9910
P04968,1,0.9954
P05585,1,0.0117
P02181,1,0.9404
P05160,1,0.1378
P00954,0,0.3475
P03245,1,0.3272
P01013,0,0.2887
P04125,1,0.9619
P02369,1,0.6439
P03638,1,0.9844
P02384,1,0.0835
P05518,1,0.9969
P03848,1,0.0756
P02026,1,0.9658
P03196,1,0.8377
P04070,1,0.9723
P03779,1,0.1487
P01690,0,0.0085
P00803,0,0.0167
P04064,1,0.6566
P05128,1,0.9725
P04951,1,0.8724
P02570,1,0.2921
P04157,1,0.9983
P04279,1,0.9663
P05059,1,0.5581
P01681,0,0.2054
P01403,0,0.3671
P01615,0,0.1261
P02898,1,0.9509
P01010,0,0.8583
P04953,1,0.9596
P02619,1,0.9106
P05554,1,0.9961
P04779,1,0.3251
P02917,1,0.0247
P03669,1,0.9988
P03636,1,0.9967
P02680,1,0.9926
P03371,1,0.9223
P04069,1,0.9942
P03728,1,0.9848
P01660,0,0.1230
P00863,0,0.2236
P04435,1,0.9808
P05245,1,0.8352
P04210,1,0.7688
P03023,1,0.9732
P03847,1,0.9823
P05583,1,0.5389
P02074,1,0.9467
P04207,1,0.9689
P02644,1,0.9891
P01117,0,0.3944
P02512,1,0.9921
P04448,1,0.9630
P02965,1,0.1451
P04233,1,0.9014
P00648,0,0.6554
P05819,1,0.8691
P03453,1,0.9807
P03726,1,0.9754
P04608,1,0.1078
P04280,1,0.9863
P05210,1,0.5089
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42172,0.33184,0.203,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.03002,0.01912,0.069,0.000,-1.6371,-1.0163
2,Sobel y (horizontal edges),0.03803,0.02634,0.074,0.000,-2.0741,-1.3583
3,Laplacian,0.01447,0.00978,0.071,0.000,-1.3367,-0.8905
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00290,0.00218,0.172,0.000,-0.1974,-0.1298
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00367,0.00236,0.077,0.000,-0.2979,-0.1910
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00427,0.00315,0.097,0.000,-0.3277,-0.2220
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00383,0.00246,0.079,0.000,-0.3039,-0.1979
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00871,0.00615,0.124,0.000,-0.7697,-0.4801
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00813,0.00553,0.082,0.000,-0.7445,-0.4801
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01234,0.00876,0.077,0.000,-1.1410,-0.7695
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00833,0.00565,0.080,0.000,-0.7523,-0.4915
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00912,0.00649,0.108,0.000,-0.7799,-0.4957
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01043,0.00732,0.085,0.000,-0.9197,-0.6038
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01183,0.00843,0.075,0.000,-1.0611,-0.7176
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01063,0.00742,0.081,0.000,-0.9294,-0.6151

## FABLE52 (turn 11)

**FINAL**

## What pass 11 told me

- **Equal Sobel x columns made no measurable difference, so I am not adopting it.** On mostly the same images (228 of 256 shared), v4 scored 0.9072 and v8 scored 0.9076. I said beforehand that this change had to earn its place, and it did not.
- **Both medial columns show the same class ratio for Sobel x.** Comparing this pass's contribution with pass 5's, pneumonia energy is roughly 0.6 of normal in each column. Column 2 (heart border into the left lung) carries about 1.5 times the energy of column 1, so the original pattern is harmless.
- **The final readout is therefore v7**, exactly as run in pass 10.

## The final design

**What I saw in the examples.** Normal films have dark lungs crossed by crisp bright ribs, with sharp heart and vessel borders. Pneumonia films are hazier, and the ribs and heart border are washed out. Pneumonia films are also often framed wider, with thicker black bars, and the "R" marker sits in a different place. Those are framing habits, not disease.

**What the readout measures.** It measures one thing: edge energy in the medial lung fields. Less edge energy means a higher P(pneumonia).

- **Cells used:** grid rows 1–2 and columns 1–2 only. These four cells hold most of both lungs, the hila and the heart borders.
- **Cells at zero:**
  - Rows 0 and 3 (neck, abdomen, black bars) are zero by design. They mostly measure how the film was cropped.
  - Columns 0 and 3 (chest wall, arms, background, "R" marker) are zero because dropping them raised AUROC from 0.861 to 0.908 on the same images.
- **Filters 1–15:** all negative. Before the ×2 medial scaling, the weights are:
  - Sobel x: −6, at half weight in column 1 and full weight in column 2.
  - Sobel y: −6.
  - Laplacian: −10.
  - 2.5 px Gabors: −8.
  - 4 px and 6 px Gabors: −10.
- **Filter 0 (brightness):** zero everywhere. Lung-row brightness was the same in both classes (0.471 against 0.477) and only added noise. Brightness in the outer rows is the framing cue.
- **Bias:** +11.0. This is a round calibration constant placed between the two classes' typical edge totals, which were about −12.5 on normal and −8.0 on pneumonia in pass 10. It does not affect AUROC.

## Every pass I used

| Pass | Version | What I changed and why | AUROC | Verdict |
|---|---|---|---|---|
| 1 | v1 | First design: brightness of lungs minus surroundings, plus negative edge weights on all lung-row cells. | 0.939 | Bias far off (specificity 0.20). The brightness signal turned out to be the black bars. |
| 2 | v2 | Brightness on lung rows only as a contrast normaliser, zero bias, vertical-stripe Gabors halved. | 0.827 | Worse. Lung brightness was pure noise. Reverted. |
| 3 | v3 | Removed brightness entirely; bias +10. | 0.861 | Kept. It uses no framing cue. |
| 4 | v3 | Unchanged, re-run on the pass-1 images as a baseline. | 0.881 | The framing cue is worth about 0.06 here. I chose not to use it. |
| 5 | v4 | Dropped the lateral columns (marker, skin edge, arms) and doubled the medial ones. | 0.907 | Promising, but no same-image baseline yet. |
| 6 | v4 | Unchanged, on the pass-3 images; bias +10.5. | 0.908 | Confirmed against v3's 0.861. Kept. |
| 7 | v4 | Unchanged, on the pass-1 images; bias +10.25. | 0.928 | Baseline complete. Only 0.011 below v1. |
| 8 | v5 | Row 1 × 1.5 and row 2 × 0.5, because I suspected row 2 was mostly abdomen. | 0.909 | No gain over 0.907. Both rows separate equally. Reverted. |
| 9 | v6 | Dropped the Laplacian and the 2.5 px Gabors, hoping for robustness. | 0.906 | No gain over 0.9075. Reverted. |
| 10 | v7 | Vertical-stripe Gabors back to full weight, because the reason for halving them was disproved in pass 5; bias +11.0. | 0.928 | Same as v4's 0.9276. Kept as the simpler design. |
| 11 | v8 | Sobel x at equal weight on both medial columns. | 0.908 | No gain over 0.907. Not adopted. |

I used 11 of the 20 passes. The remaining ideas are all within the noise of a 256-image batch, so further passes would be tuning to that noise.

## Caveats

- **The bias values were chosen by reading the report.** Every bias from pass 3 onwards is a round constant I picked after looking at the class contribution totals and the sensitivity/specificity balance. None is a computed formula of the report, but they are informed by it. If that is closer to the fitting rule than you intended, the weights stand on their own and only the 0.5 threshold is affected.
- **The readout is not invariant to image contrast.** A hospital whose images are processed with more or less contrast will shift every logit. That would hurt accuracy, sensitivity and specificity at P = 0.5 more than AUROC.
- **Robustness at another hospital is untested.** I left out the framing cue because I believe it will not transfer, but the practice images all come from one hospital and cannot confirm that. On this hospital the choice costs about 0.01 AUROC.
- **The practice scores are slightly optimistic.** I made about six keep-or-revert decisions on the same 782 images.

## Predicted AUROC

- **Held-out images from the same hospital:** about 0.91 (range 0.89–0.93), with sensitivity and specificity both around 0.85.
- **The other hospital:** lower and much less certain, perhaps 0.80–0.90. The balance at P = 0.5 may be off there.

```python
# readout_final.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields, equal weight
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # medial-only -> double the per-cell weights

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used (lung brightness is class-neutral; outer-row brightness is framing).

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight. Crisp = normal.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): all four orientations at the same weight.
    for f in (4, 5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): all four orientations at the same weight.
    for f in (8, 9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): all four orientations at the same weight.
    for f in (12, 13, 14, 15):
        put(f, -10.0)

    # ---- Bias: round calibration constant between the two classes' typical edge totals.
    bias = 11.0

    weights = W.reshape(256)
    return weights, bias
```