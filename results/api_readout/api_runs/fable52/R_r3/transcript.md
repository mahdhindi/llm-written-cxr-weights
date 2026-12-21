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

# PRACTICE PASS 1

This is a first, deliberately simple readout. I have not run anything yet, so the bias and the weight scales are estimates that I expect to correct from the first filter report.

## What I saw in the 16 examples

- **Framing.** The lungs sit in the middle of the frame, roughly grid rows 1–2 (y ≈ 55–170). Row 0 is neck, shoulders, clavicles, often the chin, and the top black bar. Row 3 is diaphragm, abdomen and the bottom black bar.
- **Normal films** (04, 05, 08, 11, 13) have dark, well-aerated lungs. The ribs are crisp bright bars with dark interspaces, and the heart and chest-wall borders are sharp.
- **Pneumonia films** (03, 06, 10, 15, 16) have grey, hazy lungs. The contrast between ribs and interspaces is washed out and the heart borders are blurred. That is what consolidation and interstitial infiltrate look like at 224 px.
- **Subtle cases exist.** Examples 01 and 09 are pneumonia but look fairly clean, so I do not expect perfect separation.
- **Aspect ratio.** The pneumonia examples tend to be wider, with larger black bars top and bottom. That is an acquisition artefact, not disease, so I do not build on it; it leaks only mildly into the brightness reference below.

## Design

1. **Filter 0 (brightness): lung opacity contrast.** Weights are +3 on the eight cells of rows 1–2 and −3 on the eight cells of rows 0 and 3. The weights sum to zero, so a uniform exposure offset cancels. Brighter lungs relative to the periphery push toward pneumonia.

2. **Filters 1–2 (Sobel): border sharpness.** Weights are −3 on rows 1–2 and 0 elsewhere. Sharp rib edges, heart border and chest-wall interface indicate aerated lung, so they push toward normal.

3. **Filter 3 (Laplacian): dark interspaces.** Weights are −6 on rows 1–2. The filter fires on small dark gaps, such as interspaces between ribs, which are more pronounced in aerated lung.

4. **Filters 4–7 (Gabor, 2.5 px): fine detail.** Weights are −5 on rows 1–2. Their responses are small, so the weight is larger.

5. **Filters 8–15 (Gabor, 4 and 6 px): rib visibility.** Weights are −3 on rows 1–2. These kernels are in effect bright-bar detectors about the width of a rib at this resolution. Ribs standing out against dark lung push toward normal.

6. **Rows 0 and 3 get zero weight on all edge filters.** Clavicles, chin, bar edges and bowel gas are not lung findings.

7. **Bias = +4.5.** I estimated typical feature sizes: Sobel about 0.03 per cell, 4–6 px Gabors about 0.02, 2.5 px Gabors about 0.008, Laplacian about 0.006, and a brightness contrast of about +2 logits. That puts the edge terms at roughly −6.5, so +4.5 should centre the logit near 0. This is the least certain number and I will recentre it from the report.

I used uniform row masks on purpose. They make the per-filter contributions in the report easy to read, so I can see which filters have the wrong sign or carry no signal in the lung band.

## Expected AUROC

About 0.80 for this first pass. Accuracy at 0.5 may be poor until the bias is recentred.

```python
# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Region masks on the 4x4 grid (row 0 = top of image).
    lung = np.zeros((4, 4), dtype=np.float64)
    lung[1:3, :] = 1.0            # rows 1-2: the lung / heart band
    periphery = 1.0 - lung        # rows 0 and 3: neck/shoulders and abdomen/bars

    # Filter 0: lung brightness relative to the periphery (zero-sum => exposure offset cancels).
    W[0] = 3.0 * (lung - periphery)

    # Edge / texture filters: crisp structure inside the lung band argues for NORMAL.
    edge_weight = {
        1: -3.0, 2: -3.0,                      # Sobel x, y
        3: -6.0,                               # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,    # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,  # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0 # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = w * lung

    bias = 4.5
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 1/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9484 | accuracy 0.8164 | sensitivity 1.0000 | specificity 0.2769
mean P(pneumonia): pneumonia images 0.9897, normal images 0.7172
practice_image_id,label,p_pneumonia
P03118,1,0.7670
P03891,1,0.9727
P02974,1,0.9981
P00698,0,0.9975
P01548,0,0.9991
P03352,1,0.9999
P05696,1,0.9993
P02353,1,0.9397
P01763,0,0.9727
P02163,1,0.9999
P00775,0,0.8909
P02179,1,0.9999
P05811,0,0.9942
P04437,1,0.9998
P01654,0,0.3316
P02053,1,0.9994
P03514,1,0.9965
P03434,1,1.0000
P01287,0,0.9383
P03126,1,0.9850
P01915,0,0.9467
P05775,1,0.9991
P05570,1,0.9998
P05057,1,1.0000
P00760,0,0.8905
P04940,1,1.0000
P04256,1,0.9964
P04906,1,0.9881
P03664,1,0.9964
P04954,1,0.9973
P04078,1,1.0000
P05269,1,0.9993
P00952,0,0.0382
P05809,0,0.9921
P04939,1,0.9981
P04495,1,0.9999
P05821,1,1.0000
P01172,0,0.6714
P03015,1,0.9981
P00821,0,0.9549
P01401,0,0.9658
P03024,1,0.9996
P05105,1,0.9961
P01118,0,0.8648
P03846,1,0.9995
P00665,0,0.9323
P05240,1,1.0000
P02183,1,0.9999
P03027,1,0.9999
P01570,0,0.7927
P02533,1,0.9833
P04609,1,1.0000
P04970,1,0.9967
P03860,1,0.9972
P04499,1,0.9981
P03304,1,0.9996
P02531,1,0.9388
P04468,1,0.9910
P02397,1,0.9998
P01128,0,0.9657
P00628,0,0.1800
P02682,1,0.9998
P03858,1,0.9998
P03894,1,0.9991
P05130,1,0.9999
P02273,1,0.9990
P03242,1,0.9976
P04835,1,0.9999
P04814,1,0.9997
P04432,1,0.9991
P03028,1,0.9974
P05226,1,1.0000
P05127,1,0.9978
P04079,1,1.0000
P04955,1,0.9957
P02180,1,0.8937
P04501,1,0.9986
P02504,1,1.0000
P02300,1,0.9998
P04836,1,0.8890
P02743,1,0.9997
P03244,1,0.9910
P04126,1,0.9994
P04443,1,1.0000
P05516,1,1.0000
P03025,1,0.9981
P01360,0,0.3282
P03317,1,0.9998
P02339,1,1.0000
P02973,1,0.9994
P04947,1,0.9975
P00729,0,0.9509
P01931,0,0.9054
P03355,1,1.0000
P04447,1,0.9994
P02554,1,1.0000
P04451,1,0.9923
P03036,1,0.9660
P00862,0,0.1408
P02408,1,0.9999
P05672,1,1.0000
P05738,1,1.0000
P05369,1,1.0000
P03319,1,1.0000
P00816,0,0.9620
P01533,0,0.9327
P01735,0,0.9337
P03639,1,0.9998
P05586,1,0.9999
P00679,0,0.9567
P04490,1,1.0000
P01047,0,0.9979
P02052,1,0.9965
P03026,1,0.9994
P02191,1,1.0000
P05208,1,1.0000
P02797,1,0.9936
P03782,1,0.9999
P00638,0,0.7629
P05808,0,0.9961
P04904,1,0.9744
P02152,1,1.0000
P01972,1,0.9948
P03839,1,0.9984
P03632,1,1.0000
P04483,1,0.9967
P02362,1,0.9897
P02368,1,1.0000
P05807,1,0.9997
P03072,1,0.9988
P03181,1,0.9982
P02272,1,1.0000
P05358,1,1.0000
P01963,1,1.0000
P02207,1,0.9997
P04467,1,0.8998
P02911,1,1.0000
P01109,0,0.8800
P00861,0,0.3764
P03354,1,0.9942
P02033,1,0.9636
P01381,0,0.0056
P00802,0,0.8143
P03294,1,0.9997
P00858,0,0.6185
P04936,1,1.0000
P02777,1,0.9996
P02555,1,1.0000
P02185,1,0.9827
P02080,1,0.9991
P01678,0,0.9377
P01119,0,0.1887
P01032,0,0.9866
P04867,1,0.9994
P00866,0,0.9944
P03929,1,1.0000
P04602,1,0.9855
P03392,1,0.9948
P04128,1,0.9995
P04438,1,1.0000
P05806,1,1.0000
P03269,1,0.9988
P05654,1,1.0000
P05161,1,0.9894
P01388,0,0.5559
P00687,0,0.6865
P01658,0,0.9439
P04907,1,1.0000
P02383,1,0.9993
P02630,1,0.9969
P02752,1,1.0000
P03017,1,1.0000
P01252,0,0.7959
P04309,1,0.6813
P04909,1,0.9999
P01801,0,0.6212
P05408,1,1.0000
P05318,1,0.9967
P03263,1,0.9987
P04260,1,0.9989
P02912,1,1.0000
P04638,1,0.9714
P04158,1,0.9977
P00728,0,0.3785
P04989,1,0.9886
P04449,1,0.9999
P04258,1,0.9940
P03014,1,1.0000
P02681,1,0.9999
P05422,1,0.9998
P02359,1,1.0000
P01707,0,0.3652
P01856,0,0.1413
P05773,1,1.0000
P01978,1,0.9999
P00855,0,0.9951
P04621,1,1.0000
P01023,0,0.3778
P01126,0,0.4610
P03013,1,0.9992
P03533,1,0.9997
P04969,1,0.9869
P01513,0,0.8554
P01950,0,0.9918
P05442,1,0.5913
P05026,1,1.0000
P01444,0,0.2118
P02184,1,0.9993
P03182,1,1.0000
P05375,1,0.9962
P01543,0,0.9782
P02503,1,0.9669
P00746,0,0.9884
P04905,1,0.9954
P04496,1,0.9549
P00797,0,0.6761
P04068,1,0.9993
P01662,0,0.2515
P02776,1,0.9999
P01122,0,0.9368
P03122,1,1.0000
P02392,1,0.9704
P05745,1,0.9998
P01314,0,0.0852
P02270,1,0.9991
P03349,1,0.9995
P01274,0,0.6964
P03034,1,1.0000
P02454,1,0.9981
P01235,0,0.9529
P05460,1,0.9938
P05121,1,0.9998
P04431,1,0.9949
P05569,1,0.9992
P02954,1,0.9999
P03116,1,0.9990
P05794,1,1.0000
P02396,1,0.9996
P02034,1,0.9963
P02763,1,0.9996
P01686,0,0.3025
P04081,1,0.9998
P01862,0,0.4789
P02953,1,1.0000
P05374,1,0.9999
P00791,0,0.9870
P04440,1,0.9999
P03413,1,0.9999
P05818,1,1.0000
P03083,1,0.9949
P04067,1,0.9987
P04990,1,0.9938
P01635,0,0.9131
P03634,1,0.9986
P03198,1,1.0000
P03303,1,0.9986
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42770,0.33746,0.193,0.000,+2.6296,+7.3512
1,Sobel x (vertical edges),0.02972,0.01866,0.066,0.000,-0.9444,-0.6833
2,Sobel y (horizontal edges),0.03748,0.02584,0.060,0.000,-0.9100,-0.6274
3,Laplacian,0.01429,0.00974,0.080,0.000,-0.8001,-0.5907
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00218,0.180,0.000,-0.1443,-0.1285
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00366,0.00234,0.079,0.000,-0.1920,-0.1377
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00419,0.00304,0.104,0.000,-0.1510,-0.1071
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00377,0.00243,0.079,0.000,-0.1994,-0.1424
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00858,0.00610,0.136,0.000,-0.2645,-0.2189
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00809,0.00547,0.076,0.000,-0.2210,-0.1638
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01221,0.00860,0.074,0.000,-0.2680,-0.1892
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00819,0.00557,0.081,0.000,-0.2257,-0.1672
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00899,0.00643,0.122,0.000,-0.2583,-0.2112
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00724,0.082,0.000,-0.2664,-0.2030
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00831,0.073,0.000,-0.2611,-0.1903
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01047,0.00734,0.084,0.000,-0.2709,-0.2061

## FABLE52 (turn 1)

# PRACTICE PASS 2

## The 0.948 from pass 1 is mostly a shortcut, not pneumonia detection

Most of the pass-1 separation came from the black letterbox bars, not from the lungs. In pass 1 I said the aspect-ratio artefact would leak "only mildly" into the brightness term; the report shows that was wrong.

I worked this out from filter 0's mean and its contribution, which together give its brightness in the two regions I weighted:

| Region | Normal | Pneumonia |
|---|---|---|
| Lung band (rows 1–2) | 0.483 | 0.491 |
| Periphery (rows 0 and 3) | 0.373 | 0.184 |

- **Lung brightness barely differs.** The lung band is essentially equally bright in the two classes.
- **The periphery carries the difference.** It is half as bright on pneumonia images, which matches the wider pneumonia films with black bars top and bottom that I saw in the examples.
- **That term dominated the logit.** Filter 0 separated the class means by about 4.7 logits. All 15 edge filters together separated them by about 1.4.

So my "lung opacity contrast" was in practice a letterbox detector. It would score well on held-out images from the same source and could fail or reverse at a hospital that frames films differently. I am removing it rather than keeping the score.

## What changes in this pass

1. **Filter 0 weights are all set to zero.** Nothing in the readout now reads brightness, and nothing reads rows 0 or 3, where the bars are.
2. **Edge filter weights are multiplied by 3, with the same relative sizes as pass 1.** The edge filters now carry the whole decision, and 1.4 logits between class means was too little spread. This does not change the ranking, so the AUROC change from pass 1 measures the shortcut's share cleanly.
3. **Bias is +14.** With tripled weights the reported edge contributions come to about −16 on normal and −12 on pneumonia images. I chose +14 as a round number that puts zero between them. Pass 1's +4.5 was far too high (specificity 0.28).

The lung-band edge signal looks real: Sobel x averages about 0.039 per lung-band cell on normal images and 0.028 on pneumonia. That fits the radiology, since infiltrate blurs rib, vessel and heart-border contrast.

One caveat remains. The report is per filter, not per cell, so I cannot yet rule out that framing differences also affect the lung band itself. I plan to probe that in a later pass by restricting to the central cells.

## Next steps, depending on this result

- **Down-weight the 0° Gabors (filters 4, 8, 12).** They respond to vertical lines such as spine, trachea and tubes rather than ribs, and they were the weakest separators.
- **Try a brightness term confined to the lung band**, which cannot see the bars.

## Expected AUROC

About 0.87, clearly below pass 1. The drop is the size of the shortcut.

```python
# readout_v2.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Lung band: grid rows 1-2. Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) get no weight at all.
    lung = np.zeros((4, 4), dtype=np.float64)
    lung[1:3, :] = 1.0

    # Filter 0 (brightness): removed. In pass 1 its lung-vs-periphery contrast was
    # driven by the black letterbox bars, not by lung opacity.
    W[0] = 0.0

    # Edge / texture filters: crisp structure inside the lung band argues for NORMAL.
    # Same relative weights as pass 1, uniformly scaled by 3.
    scale = 3.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * lung

    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 2/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8826 | accuracy 0.8125 | sensitivity 0.8000 | specificity 0.8525
mean P(pneumonia): pneumonia images 0.7366, normal images 0.1920
practice_image_id,label,p_pneumonia
P02896,1,0.8925
P01036,0,0.1751
P02571,1,0.0244
P03637,1,0.7869
P01677,0,0.0030
P03859,1,0.2767
P02569,1,0.8787
P04159,1,0.9881
P02584,1,0.9852
P04290,1,0.9933
P03270,1,0.8358
P02873,1,0.7114
P04072,1,0.9412
P02132,1,0.5783
P05469,1,0.0147
P05028,1,0.9918
P03893,1,0.0725
P05587,1,0.2299
P04607,1,0.7262
P05241,1,0.9843
P00701,0,0.5081
P02267,1,0.9220
P02583,1,0.7034
P00661,0,0.0212
P02888,1,0.3528
P02987,1,0.9846
P01294,0,0.6595
P05793,1,0.9647
P03336,1,0.9670
P05239,1,0.9810
P01211,0,0.0026
P03730,1,0.9941
P03322,1,0.6820
P04339,1,0.9719
P02073,1,0.9121
P04452,1,0.9812
P02679,1,0.8184
P01984,1,0.4636
P03271,1,0.0774
P01883,0,0.2228
P04120,1,0.5532
P05126,1,0.9880
P01922,0,0.0468
P04088,1,0.0116
P01474,0,0.0318
P02169,1,0.9622
P01736,0,0.0125
P01783,0,0.1196
P05717,1,0.9879
P04637,1,0.9888
P01997,1,0.0033
P05106,1,0.8085
P01250,0,0.0563
P05125,1,0.9902
P02952,1,0.9845
P03665,1,0.9707
P01206,0,0.0086
P03725,1,0.9777
P01794,0,0.0823
P00620,0,0.6620
P00856,0,0.3153
P01728,0,0.0024
P04868,1,0.6965
P05517,1,0.0694
P01304,0,0.0242
P01479,0,0.0258
P04778,1,0.9069
P02081,1,0.9982
P03845,1,0.9811
P01279,0,0.0141
P04338,1,0.8705
P01313,0,0.5986
P02038,1,0.9520
P04105,1,0.9972
P03320,1,0.9793
P02268,1,0.9925
P04073,1,0.9913
P03438,1,0.9899
P01404,0,0.5411
P03840,1,0.9922
P05616,1,0.5340
P03372,1,0.9828
P05805,1,0.9831
P02095,1,0.9901
P00753,0,0.0225
P04066,1,0.0281
P03857,1,0.9907
P04341,1,0.1571
P03223,1,0.3022
P00639,0,0.0468
P01483,0,0.3823
P02784,1,0.9861
P04082,1,0.1607
P01821,0,0.0175
P04505,1,0.5825
P02556,1,0.0106
P05029,1,0.9984
P04834,1,0.9116
P04816,1,0.1521
P05304,1,0.9959
P02100,1,0.9976
P04952,1,0.9362
P02842,1,0.6744
P05494,1,0.9282
P02874,1,0.9822
P05737,1,0.9301
P04606,1,0.7690
P04257,1,0.7929
P05634,1,0.9726
P01028,0,0.0385
P04209,1,0.7273
P04815,1,0.8828
P03022,1,0.9817
P03295,1,0.9902
P04497,1,0.9935
P01342,0,0.0528
P03849,1,0.5750
P05209,1,0.9438
P00745,0,0.0238
P01035,0,0.3450
P02561,1,0.5340
P01422,0,0.0950
P02364,1,0.3089
P04938,1,0.9457
P05242,1,0.9755
P03316,1,0.9135
P05548,1,0.5976
P02913,1,0.9544
P03121,1,0.8620
P05030,1,0.9966
P01502,0,0.5756
P01300,0,0.1066
P00663,0,0.3998
P02916,1,0.9836
P05412,1,0.9956
P02645,1,0.9648
P04991,1,0.9808
P04311,1,0.0738
P01819,0,0.0121
P04259,1,0.5993
P02988,1,0.0061
P03856,1,0.7004
P01611,0,0.0346
P00946,0,0.1764
P00770,0,0.4517
P05612,1,0.8686
P05243,1,0.9932
P01258,0,0.0699
P04127,1,0.9324
P04968,1,0.9622
P05585,1,0.0002
P02181,1,0.7573
P05160,1,0.4481
P00954,0,0.6667
P03245,1,0.3512
P01013,0,0.4027
P04125,1,0.8266
P02369,1,0.5013
P03638,1,0.9839
P02384,1,0.0276
P05518,1,0.9437
P03848,1,0.0014
P02026,1,0.5238
P03196,1,0.7938
P04070,1,0.9421
P03779,1,0.0433
P01690,0,0.0010
P00803,0,0.0357
P04064,1,0.9292
P05128,1,0.8740
P04951,1,0.8964
P02570,1,0.1431
P04157,1,0.9980
P04279,1,0.9845
P05059,1,0.1837
P01681,0,0.0876
P01403,0,0.1084
P01615,0,0.0487
P02898,1,0.9157
P01010,0,0.9407
P04953,1,0.9212
P02619,1,0.6359
P05554,1,0.8732
P04779,1,0.9619
P02917,1,0.1011
P03669,1,0.9985
P03636,1,0.9970
P02680,1,0.9206
P03371,1,0.8913
P04069,1,0.8984
P03728,1,0.9144
P01660,0,0.0397
P00863,0,0.1042
P04435,1,0.8378
P05245,1,0.8837
P04210,1,0.1867
P03023,1,0.9475
P03847,1,0.8199
P05583,1,0.1188
P02074,1,0.9470
P04207,1,0.9079
P02644,1,0.9944
P01117,0,0.1933
P02512,1,0.9821
P04448,1,0.9855
P02965,1,0.0466
P04233,1,0.6199
P00648,0,0.2219
P05819,1,0.5093
P03453,1,0.9648
P03726,1,0.8252
P04608,1,0.1365
P04280,1,0.6631
P05210,1,0.5812
P00654,0,0.4357
P01522,0,0.1011
P04445,1,0.9963
P03663,1,0.9954
P01490,0,0.1373
P05207,1,0.0159
P03114,1,0.7067
P05251,1,0.9852
P00747,0,0.1177
P05356,1,0.9842
P03729,1,0.1108
P02494,1,0.9978
P02532,1,0.8793
P03781,1,0.9444
P02407,1,0.9984
P03370,1,0.7050
P05635,1,0.8326
P02509,1,0.0426
P03350,1,0.9878
P02076,1,0.9629
P05810,0,0.8072
P02778,1,0.5722
P03458,1,0.9830
P03068,1,0.8545
P01396,0,0.0102
P01145,0,0.0246
P05774,1,0.1869
P00695,0,0.1837
P04080,1,0.6630
P03662,1,0.8719
P05718,1,0.9842
P05642,1,0.9516
P01675,0,0.0183
P05740,1,0.3035
P02182,1,0.8039
P03115,1,0.1785
P04160,1,0.8994
P04387,1,0.8531
P03495,1,0.9616
P04430,1,0.9861
P04489,1,0.9769
P01928,0,0.0418
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42206,0.33318,0.204,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.03006,0.01912,0.072,0.000,-2.8683,-2.0878
2,Sobel y (horizontal edges),0.03772,0.02632,0.078,0.000,-2.7599,-1.9667
3,Laplacian,0.01436,0.00982,0.079,0.000,-2.4179,-1.8003
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00290,0.00219,0.182,0.000,-0.4424,-0.3813
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00366,0.00235,0.080,0.000,-0.5768,-0.4142
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00425,0.00313,0.093,0.000,-0.4597,-0.3358
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00380,0.00245,0.082,0.000,-0.6064,-0.4318
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00869,0.00618,0.137,0.000,-0.8060,-0.6594
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00810,0.00554,0.086,0.000,-0.6631,-0.4981
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01228,0.00875,0.076,0.000,-0.8104,-0.5907
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00829,0.00565,0.087,0.000,-0.6880,-0.5114
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00909,0.00652,0.121,0.000,-0.7851,-0.6401
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01040,0.00733,0.089,0.000,-0.8003,-0.6204
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01177,0.00843,0.077,0.000,-0.7886,-0.5921
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01058,0.00744,0.089,0.000,-0.8261,-0.6326

## FABLE52 (turn 2)

# PRACTICE PASS 3

## Reading pass 2

- **The shortcut removal held up.** With no brightness term and no weight on rows 0 and 3, AUROC is 0.883, and the bias is roughly centred (sensitivity 0.80, specificity 0.85). The mean logit is about −2.3 on normal and +1.8 on pneumonia images.
- **I overstated one thing last time.** I said the drop from pass 1 would measure the shortcut's share "cleanly". It does not, because pass 2 ran on a different 256 images. With about 61 normals per pass, AUROC carries roughly ±0.025 of sampling noise, so the 0.065 drop is real in direction but not precise.
- **Paired comparisons are possible later.** The practice set cycles (782 images, 256 per pass), so pass 5 will reuse about 95% of pass 2's images, and pass 4 about 95% of pass 1's. I will rely on those pairs and not read anything into differences under about 0.03 between unpaired passes.
- **A cruder readout would score higher here.** Each edge filter averaged over all 16 cells has a separation of 0.07–0.09, equivalent to an AUROC of about 0.92. My lung-band readout scores less because it ignores rows 0 and 3, which is where the black bars suppress edge response. I am accepting that cost on purpose.
- **In the lung band, most filters fall by about a quarter on pneumonia.** For example, Sobel x averages 0.040 per cell on normal and 0.029 on pneumonia images. The exception is the 0° Gabors (filters 4, 8, 12), which fall by only 14–18%. They respond to vertical lines such as spine and mediastinum, which do not depend on lung aeration. That fits a real lung effect better than a pure contrast difference, but it does not prove it.

## What this pass tests

The open question from pass 2 is whether framing still leaks into the lung band through the outer columns.

- **Central columns (x = 56–168)** hold most of both lung fields and the mediastinum in every example, whatever the aspect ratio.
- **Outer columns (0 and 3)** hold chest wall, arms, background and only a lateral strip of lung. What falls there depends on how the film was framed and how the arms were positioned.

So this pass makes one change: weights only on the four central cells (rows 1–2, columns 1–2), with the same relative filter weights as pass 2.

- **Scale.** I doubled the scale from 3 to 6, since four cells now do the work of eight.
- **Bias = +16.** I expect the central cells to be a little more edge-rich than the outer ones, so I raised the bias from 14. This is a guess; if it is off, accuracy will shift but AUROC will not.

## How I will read the result

I am fixing these criteria before seeing the numbers.

- **Central drop similar to the band's (about 25%) and AUROC about 0.86 or better.** The signal sits in the lung fields. I will keep the central emphasis and give the outer columns a reduced weight.
- **Central drop much smaller and AUROC clearly lower.** Much of pass 2's separation came from the outer columns. I cannot tell from the report alone whether that part is lateral lung or framing, so I would keep only a modest outer weight and say so.

Either way I will confirm on pass 5 against pass 2's images.

## Changes queued for later passes

1. Down-weight the 0° Gabors.
2. Shrink the finest-scale filters (Laplacian and 2.5 px Gabors). They are the most sensitive to wires, noise and scanner sharpness, so the least likely to transfer to another hospital.
3. Try brightness of the central lung cells as an exposure reference for the edge terms. Those cells cannot see the bars.

## Expected AUROC

About 0.86, with a plausible range of 0.82–0.90 given the noise.

```python
# readout_v3.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight in this probe.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): still unused.
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Same relative weights as passes 1-2; scale doubled because 4 cells replace 8.
    scale = 6.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    bias = 16.0
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 3/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9049 | accuracy 0.8086 | sensitivity 0.9396 | specificity 0.4865
mean P(pneumonia): pneumonia images 0.9241, normal images 0.5160
practice_image_id,label,p_pneumonia
P01903,0,0.0003
P01685,0,0.4544
P01303,0,0.4942
P00718,0,0.8322
P04427,1,0.9954
P02816,1,0.9795
P03855,1,0.9410
P04071,1,0.9992
P05166,1,0.9962
P03272,1,0.9979
P04488,1,0.9998
P01236,0,0.7487
P03393,1,0.9988
P01170,0,0.0577
P05056,1,0.9999
P05224,1,0.9995
P03318,1,0.9998
P04446,1,0.9995
P04444,1,0.9981
P05380,1,0.9999
P02781,1,0.9999
P03016,1,0.9980
P01059,0,0.0477
P04123,1,0.2051
P04091,1,0.9994
P02914,1,0.9965
P02079,1,0.9958
P05525,1,0.9980
P01550,0,0.6441
P02550,1,0.9992
P00768,0,0.0200
P01373,0,0.7789
P04090,1,0.9999
P04910,1,0.9959
P05725,1,0.9983
P01769,0,0.0357
P01692,0,0.0437
P02955,1,0.9994
P03086,1,0.9994
P04502,1,0.9999
P05167,1,0.8269
P05107,1,0.9954
P05804,1,0.9961
P01867,0,0.3677
P01498,0,0.2877
P03631,1,0.9998
P05032,1,0.9826
P02358,1,0.9987
P05225,1,0.9993
P02551,1,0.9988
P05580,1,0.9999
P05058,1,0.9999
P02164,1,0.2808
P00789,0,0.0687
P01198,0,0.9485
P00854,0,0.9633
P02915,1,0.9995
P01021,0,0.5023
P05641,1,0.9998
P01962,1,0.9999
P03373,1,0.9999
P04491,1,0.9548
P03222,1,0.9972
P02558,1,0.9159
P01111,0,0.9490
P03199,1,0.9952
P04340,1,0.9992
P04482,1,0.9993
P04310,1,0.9994
P05120,1,0.9999
P05027,1,0.9998
P05653,1,0.8864
P02068,1,0.9918
P04292,1,0.9988
P04988,1,0.9998
P03351,1,0.9996
P01508,0,0.9923
P02037,1,1.0000
P05252,1,1.0000
P05031,1,0.8423
P05159,1,0.9801
P05421,1,0.9990
P02178,1,0.9945
P01046,0,0.8539
P00749,0,0.1098
P03117,1,0.9835
P02067,1,0.9998
P01461,0,0.9209
P02972,1,0.9999
P01334,0,0.5091
P01689,0,0.4646
P01998,1,0.9968
P03454,1,0.9814
P04426,1,0.4607
P02476,1,0.9994
P05060,1,0.9882
P04500,1,0.9992
P04869,1,0.9874
P04208,1,0.2322
P02548,1,0.5457
P03780,1,0.9889
P02796,1,0.9562
P01399,0,0.4498
P04089,1,0.9996
P02131,1,0.2547
P04504,1,0.9948
P03542,1,0.9993
P01382,0,0.4596
P03727,1,0.9994
P00751,0,0.3678
P01326,0,0.3950
P01566,0,0.4575
P01603,0,0.0088
P04232,1,0.9998
P04837,1,0.9999
P03670,1,0.9997
P04603,1,0.9992
P01512,0,0.4805
P02365,1,0.7697
P02782,1,0.9701
P05270,1,0.9993
P02271,1,1.0000
P03635,1,0.9996
P03305,1,0.9987
P04623,1,0.9836
P00734,0,0.8664
P02798,1,0.9997
P02557,1,0.0731
P02398,1,0.5132
P02101,1,0.9959
P01238,0,0.0121
P04124,1,0.9995
P04946,1,0.6791
P02508,1,1.0000
P02540,1,1.0000
P04498,1,0.9991
P05537,1,0.9999
P03534,1,0.9991
P01817,0,0.0860
P03048,1,0.9937
P05823,1,0.9501
P05739,1,1.0000
P02477,1,0.6815
P05555,1,0.9299
P01804,0,0.8656
P00776,0,0.5028
P01141,0,0.1981
P02631,1,0.9007
P00684,0,0.0012
P00853,0,0.8906
P01176,0,0.0054
P00798,0,0.6815
P01005,0,0.9443
P00840,0,0.4632
P03315,1,1.0000
P04436,1,0.9996
P02027,1,0.9855
P01564,0,0.8956
P04503,1,1.0000
P01402,0,0.5515
P04450,1,0.9985
P01254,0,0.5360
P03087,1,0.9996
P01467,0,0.9998
P00748,0,0.0635
P05165,1,0.2859
P04429,1,0.9993
P03047,1,0.9994
P04119,1,0.9764
P03120,1,0.9937
P01971,1,0.9999
P03035,1,0.8742
P04428,1,0.9991
P04639,1,0.9559
P03129,1,0.9920
P02553,1,0.9963
P02360,1,0.9880
P04622,1,0.2069
P01941,0,0.9991
P01243,0,0.5649
P05673,1,0.9998
P05584,1,0.9895
P01698,0,0.3895
P04487,1,0.9993
P02620,1,0.7913
P04434,1,0.9996
P03069,1,0.8087
P02124,1,0.9999
P05055,1,0.9998
P01542,0,0.2134
P01800,0,0.4790
P01471,0,0.3076
P05615,1,0.9999
P00857,0,0.6912
P02783,1,0.9848
P01973,1,0.9956
P01171,0,0.2141
P04937,1,0.9999
P04439,1,0.9936
P04777,1,0.9998
P03243,1,0.9243
P01218,0,0.2453
P01150,0,0.0030
P03374,1,0.9995
P01390,0,0.8713
P02552,1,0.9996
P00977,0,0.9331
P02779,1,0.8680
P02361,1,0.0879
P05590,1,0.9998
P03516,1,0.9999
P00852,0,0.5555
P04833,1,0.9992
P03180,1,0.9970
P02897,1,0.9916
P02455,1,0.7495
P03892,1,0.9940
P04388,1,0.9998
P00874,0,0.6974
P05558,1,0.9809
P01454,0,0.9873
P00761,0,0.8804
P01805,0,0.7886
P03668,1,0.7729
P04104,1,0.9937
P05129,1,0.9992
P01586,0,0.0185
P02208,1,0.1495
P05407,1,0.9978
P04336,1,0.9986
P04337,1,0.9994
P04950,1,0.9937
P05244,1,1.0000
P02391,1,0.9999
P02549,1,0.1711
P03353,1,0.9996
P01558,0,0.8119
P05054,1,0.9998
P01773,0,0.8945
P01257,0,0.6152
P03633,1,0.9975
P03383,1,0.9853
P05368,1,0.9159
P01379,0,0.8143
P01110,0,0.2904
P04289,1,0.6044
P05155,1,0.9994
P05776,1,0.8665
P01743,0,0.8906
P01190,0,0.7517
P04389,1,0.9991
P03861,1,0.9940
P05338,1,0.9915
P02740,1,0.9885
P03241,1,0.9936
P04605,1,0.8478
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41531,0.33242,0.208,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02906,0.01858,0.090,0.000,-2.3740,-1.4712
2,Sobel y (horizontal edges),0.03618,0.02585,0.092,0.000,-3.0258,-1.9303
3,Laplacian,0.01386,0.00964,0.101,0.000,-2.3607,-1.5375
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00282,0.00214,0.202,0.000,-0.3632,-0.2304
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00352,0.00231,0.104,0.000,-0.5502,-0.3453
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00411,0.00308,0.109,0.000,-0.6020,-0.4018
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00366,0.00240,0.106,0.000,-0.5596,-0.3577
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00838,0.00594,0.156,0.000,-0.6701,-0.4112
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00783,0.00540,0.097,0.000,-0.6526,-0.4099
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01203,0.00862,0.080,0.000,-0.9973,-0.6565
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00803,0.00551,0.100,0.000,-0.6596,-0.4224
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00879,0.00628,0.138,0.000,-0.6781,-0.4225
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01008,0.00715,0.098,0.000,-0.8041,-0.5125
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01152,0.00829,0.082,0.000,-0.9261,-0.6099
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01029,0.00725,0.098,0.000,-0.8124,-0.5255

## FABLE52 (turn 3)

# PRACTICE PASS 4

## Reading pass 3

**Against the criteria I fixed beforehand, this is the first branch: the signal sits in the central lung cells.** I worked out the per-cell values in the four central cells from each filter's contribution and weight:

| Filter | Normal | Pneumonia | Drop |
|---|---|---|---|
| Sobel x | 0.033 | 0.020 | 38% |
| Sobel y | 0.042 | 0.027 | 36% |
| Laplacian | 0.016 | 0.011 | 35% |
| Gabor 4 px, 0° | 0.0093 | 0.0057 | 39% |
| Gabor 4 px, 90° | 0.0139 | 0.0091 | 34% |

- **The central drop is larger than the band's.** It is about 35–39%, against about 25% over the whole lung band in pass 2.
- **AUROC is 0.905 with only 4 of the 16 grid cells in use.** This is not a paired comparison with pass 2's 0.883, because the images differ and the noise is about ±0.025. I am not yet claiming central beats band.

**One argument I made in pass 2 does not hold up.** I said the 0° Gabors fell less than the other filters and that this favoured a real lung effect over a plain contrast difference. In the central cells they fall 37–39%, the same as everything else. Their smaller drop in the band must have come from the outer columns, where chest-wall and arm edges are present in both classes.

**That leaves a caveat I cannot resolve from the report.** A near-uniform drop of about a third across every filter is what pneumonia haze would produce. It is also what a globally lower-contrast film would produce, for example from a portable unit or different processing. If part of the effect is acquisition rather than disease, it will transfer less well to the other hospital.

**The bias was too high.** The mean logit was about 0 on normal and +5.8 on pneumonia images, which is why specificity was 0.49.

## This pass: one change, bias 16 → 14

The weights are identical to pass 3. Two reasons for spending a pass this way:

1. **Bias check on new images.** From pass 3's table, a bias of 14 would have given sensitivity of about 0.85 and specificity of about 0.81 on those images. I chose it by looking at that same table, so it needs a check on images it was not chosen on.
2. **A baseline for paired comparisons.** Pass 4 runs on 14 new images plus 242 of pass 1's images. This gives the central-only AUROC on nearly the same images where the letterbox readout scored 0.948. That gap is the paired estimate of the shortcut's share that I wrongly claimed to have after pass 2.

## Plan after this

- **Pass 5: the same weights again.** It runs on about 95% of pass 2's images, so it gives the paired central-versus-band answer.
- **From pass 6: one design change at a time**, each judged against the central-only baseline on the same block. The queue, in order:
  1. Outer lung-band columns at reduced weight.
  2. Shift weight from the finest filters (Laplacian, 2.5 px Gabors) to the 4–6 px Gabors and Sobel, which should depend less on scanner sharpness.
  3. A central-cell brightness term.

## Expected AUROC

About 0.89, with a plausible range of 0.86–0.92. I expect sensitivity and specificity both near 0.8.

```python
# readout_v4.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): unused.
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Weights identical to pass 3.
    scale = 6.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    # Only change from pass 3: bias 16 -> 14 (pass 3 put the normal images' mean logit near 0).
    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 4/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9309 | accuracy 0.8633 | sensitivity 0.8586 | specificity 0.8769
mean P(pneumonia): pneumonia images 0.8479, normal images 0.2184
practice_image_id,label,p_pneumonia
P03783,1,0.2547
P01107,0,0.1451
P04604,1,0.9801
P05699,1,0.1707
P02496,1,0.1247
P05502,1,0.9999
P00678,0,0.0035
P03021,1,0.9932
P05357,1,0.7893
P05746,1,0.9997
P01914,0,0.0850
P04908,1,0.9849
P04433,1,0.9992
P05168,1,0.9948
P03118,1,0.6089
P03891,1,0.9911
P02974,1,0.2619
P00698,0,0.4613
P01548,0,0.6307
P03352,1,0.9949
P05696,1,0.6035
P02353,1,0.0161
P01763,0,0.0200
P02163,1,0.9810
P00775,0,0.1047
P02179,1,0.9752
P05811,0,0.4959
P04437,1,0.9551
P01654,0,0.2092
P02053,1,0.9547
P03514,1,0.9804
P03434,1,0.9993
P01287,0,0.3680
P03126,1,0.7474
P01915,0,0.1627
P05775,1,0.4735
P05570,1,0.9430
P05057,1,0.9869
P00760,0,0.0480
P04940,1,0.9534
P04256,1,0.8253
P04906,1,0.9905
P03664,1,0.9936
P04954,1,0.9469
P04078,1,0.9930
P05269,1,0.9927
P00952,0,0.0410
P05809,0,0.6693
P04939,1,0.9859
P04495,1,0.9961
P05821,1,0.9985
P01172,0,0.0181
P03015,1,0.9986
P00821,0,0.0013
P01401,0,0.0667
P03024,1,0.9923
P05105,1,0.9636
P01118,0,0.0158
P03846,1,0.9967
P00665,0,0.0010
P05240,1,0.9996
P02183,1,0.9998
P03027,1,0.9950
P01570,0,0.3313
P02533,1,0.2863
P04609,1,0.9595
P04970,1,0.9984
P03860,1,0.0855
P04499,1,0.9991
P03304,1,0.9922
P02531,1,0.2931
P04468,1,0.9902
P02397,1,0.9724
P01128,0,0.6549
P00628,0,0.0041
P02682,1,0.9249
P03858,1,0.9074
P03894,1,0.9854
P05130,1,0.8424
P02273,1,0.9957
P03242,1,0.9787
P04835,1,0.9991
P04814,1,0.9511
P04432,1,0.9164
P03028,1,0.9989
P05226,1,0.9216
P05127,1,0.9849
P04079,1,0.9995
P04955,1,0.7978
P02180,1,0.9279
P04501,1,0.9969
P02504,1,0.6512
P02300,1,0.9619
P04836,1,0.0532
P02743,1,0.8706
P03244,1,0.9407
P04126,1,0.9876
P04443,1,0.9403
P05516,1,0.9849
P03025,1,0.9950
P01360,0,0.0206
P03317,1,0.8952
P02339,1,0.9842
P02973,1,0.9909
P04947,1,0.3487
P00729,0,0.2358
P01931,0,0.1864
P03355,1,0.9836
P04447,1,0.9982
P02554,1,0.9999
P04451,1,0.7680
P03036,1,0.8862
P00862,0,0.1832
P02408,1,0.5374
P05672,1,0.9955
P05738,1,0.9991
P05369,1,0.9997
P03319,1,0.8834
P00816,0,0.0178
P01533,0,0.2311
P01735,0,0.0519
P03639,1,0.9908
P05586,1,0.9996
P00679,0,0.0546
P04490,1,0.9961
P01047,0,0.5241
P02052,1,0.4423
P03026,1,0.9782
P02191,1,0.9998
P05208,1,0.9995
P02797,1,0.9890
P03782,1,0.9942
P00638,0,0.0054
P05808,0,0.9364
P04904,1,0.9900
P02152,1,0.9998
P01972,1,0.9997
P03839,1,0.9868
P03632,1,0.9996
P04483,1,0.9810
P02362,1,0.8496
P02368,1,0.9966
P05807,1,0.9956
P03072,1,0.2883
P03181,1,0.2496
P02272,1,0.9993
P05358,1,0.9763
P01963,1,0.9974
P02207,1,0.9886
P04467,1,0.9907
P02911,1,0.9948
P01109,0,0.0517
P00861,0,0.1786
P03354,1,0.9649
P02033,1,0.9358
P01381,0,0.0011
P00802,0,0.0009
P03294,1,0.9888
P00858,0,0.2199
P04936,1,0.9991
P02777,1,0.9902
P02555,1,0.9998
P02185,1,0.9980
P02080,1,0.9640
P01678,0,0.4762
P01119,0,0.2944
P01032,0,0.0660
P04867,1,0.9968
P00866,0,0.1265
P03929,1,0.6749
P04602,1,0.9917
P03392,1,0.9545
P04128,1,0.3652
P04438,1,0.9962
P05806,1,0.9626
P03269,1,0.9801
P05654,1,0.5382
P05161,1,0.9752
P01388,0,0.0204
P00687,0,0.3543
P01658,0,0.0625
P04907,1,0.9992
P02383,1,0.6194
P02630,1,0.3611
P02752,1,0.9607
P03017,1,0.9922
P01252,0,0.2720
P04309,1,0.9482
P04909,1,0.9994
P01801,0,0.5092
P05408,1,0.9994
P05318,1,0.2606
P03263,1,0.8680
P04260,1,0.9860
P02912,1,0.9995
P04638,1,0.3901
P04158,1,0.9909
P00728,0,0.0632
P04989,1,0.9966
P04449,1,0.6416
P04258,1,0.4374
P03014,1,0.9938
P02681,1,0.9980
P05422,1,0.3463
P02359,1,0.9950
P01707,0,0.5799
P01856,0,0.0012
P05773,1,0.9999
P01978,1,0.9999
P00855,0,0.4734
P04621,1,0.9803
P01023,0,0.1587
P01126,0,0.3544
P03013,1,0.9981
P03533,1,0.9912
P04969,1,0.9776
P01513,0,0.0946
P01950,0,0.9924
P05442,1,0.0466
P05026,1,0.9892
P01444,0,0.2778
P02184,1,0.9907
P03182,1,0.9527
P05375,1,0.9954
P01543,0,0.3970
P02503,1,0.0563
P00746,0,0.0778
P04905,1,0.9962
P04496,1,0.3031
P00797,0,0.0125
P04068,1,0.9992
P01662,0,0.1122
P02776,1,0.6398
P01122,0,0.4506
P03122,1,0.5022
P02392,1,0.0694
P05745,1,0.3719
P01314,0,0.0106
P02270,1,0.9956
P03349,1,0.9844
P01274,0,0.0690
P03034,1,0.9999
P02454,1,0.0030
P01235,0,0.4182
P05460,1,0.7347
P05121,1,0.9998
P04431,1,0.3194
P05569,1,0.9766
P02954,1,0.9926
P03116,1,0.9991
P05794,1,0.9634
P02396,1,0.9931
P02034,1,0.9936
P02763,1,0.9381
P01686,0,0.0360
P04081,1,0.7115
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42687,0.33755,0.195,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02967,0.01875,0.069,0.000,-2.4056,-1.4804
2,Sobel y (horizontal edges),0.03735,0.02590,0.063,0.000,-3.0474,-1.9062
3,Laplacian,0.01428,0.00979,0.083,0.000,-2.3660,-1.5537
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00289,0.00219,0.184,0.000,-0.3616,-0.2376
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00367,0.00235,0.081,0.000,-0.5553,-0.3503
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00418,0.00305,0.106,0.000,-0.6028,-0.3931
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00376,0.00244,0.082,0.000,-0.5632,-0.3624
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00856,0.00614,0.142,0.000,-0.6715,-0.4184
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00810,0.00549,0.077,0.000,-0.6604,-0.4133
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01220,0.00863,0.074,0.000,-1.0051,-0.6527
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00817,0.00560,0.083,0.000,-0.6593,-0.4254
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00897,0.00646,0.126,0.000,-0.6802,-0.4286
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00727,0.083,0.000,-0.8130,-0.5158
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01171,0.00833,0.073,0.000,-0.9336,-0.6081
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01044,0.00737,0.086,0.000,-0.8120,-0.5288

## FABLE52 (turn 4)

# PRACTICE PASS 5

## Reading pass 4

- **The bias of 14 held on images it was not chosen on.** Sensitivity is 0.86 and specificity 0.88. The mean logit is about −2.1 on normal and +3.7 on pneumonia images.
- **The central-cell drop repeated.** Sobel x falls 38% from normal to pneumonia in the four central cells, and the other filters fall 33–38%, as in pass 3.
- **The paired comparison with pass 1 is now available.** Pass 4 shares 242 of its 256 images with pass 1.

| Readout | Uses | AUROC on (nearly) the same images |
|---|---|---|
| Pass 1 | brightness contrast with the letterbox rows, plus band edges | 0.948 |
| Pass 4 | edges in the 4 central cells only | 0.931 |

**This corrects something I said in pass 2.** I predicted that removing the shortcut would cost about 0.065 and called pass 1's score "mostly a shortcut". The letterbox term did dominate pass 1's logit, but a readout that cannot see the bars reaches 0.931 on the same images. The shortcut's extra contribution here is therefore about 0.02, which is close to the noise for 14 non-shared images and about 65 normals. Most of the drop I saw in pass 2 came from different images and a weaker band readout.

**The caveat from pass 3 still stands.** A uniform drop of about a third across all filters could be pneumonia haze or lower-contrast acquisition. The report cannot separate the two.

## This pass: no change

The weights and bias are identical to pass 4. I am spending a pass on this for two reasons:

1. **It answers central versus band on paired images.** Pass 5 shares 242 images with pass 2, where the eight-cell band readout scored 0.883.
2. **It completes the baseline.** After this pass the central-only readout will have a score on all three image blocks (0.905 on pass 3's block and 0.931 on pass 4's). Every later design change can then be judged against the same images.

## How I will read the result

I am fixing these criteria before seeing the numbers.

- **AUROC above about 0.90:** central cells beat the band on the same images. The outer columns were diluting the signal, and I keep central-only as the base.
- **AUROC between about 0.87 and 0.90:** no real difference. I still keep central-only, because it excludes the cells whose content depends on framing and arm position.
- **AUROC below about 0.87:** the outer columns carry something the centre lacks. Testing them at reduced weight moves to the front of the queue.

## Queue from pass 6, one change per pass

1. Shift weight from the Laplacian and 2.5 px Gabors to Sobel and the 4–6 px Gabors, which should depend less on scanner sharpness.
2. Add the outer lung-band columns at reduced weight.
3. Add a central-cell brightness term.

## Expected AUROC

About 0.90, with a plausible range of 0.87–0.93.

```python
# readout_v5.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): unused.
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Weights and bias identical to pass 4 (baseline run on the pass-2 image block).
    scale = 6.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 5/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9124 | accuracy 0.8516 | sensitivity 0.8247 | specificity 0.9355
mean P(pneumonia): pneumonia images 0.8127, normal images 0.1650
practice_image_id,label,p_pneumonia
P01862,0,0.0365
P02953,1,0.9992
P05374,1,0.9993
P00791,0,0.0180
P04440,1,0.0098
P03413,1,0.9698
P05818,1,0.9971
P03083,1,0.4547
P04067,1,0.9966
P04990,1,0.9854
P01635,0,0.0291
P03634,1,0.9993
P03198,1,0.9685
P03303,1,0.9769
P02896,1,0.9773
P01036,0,0.1537
P02571,1,0.0272
P03637,1,0.9911
P01677,0,0.0004
P03859,1,0.3966
P02569,1,0.9824
P04159,1,0.9889
P02584,1,0.9875
P04290,1,0.9992
P03270,1,0.9892
P02873,1,0.8965
P04072,1,0.9927
P02132,1,0.5894
P05469,1,0.0436
P05028,1,0.9986
P03893,1,0.2777
P05587,1,0.7386
P04607,1,0.6703
P05241,1,0.9955
P00701,0,0.0790
P02267,1,0.8507
P02583,1,0.4779
P00661,0,0.0057
P02888,1,0.4029
P02987,1,0.9925
P01294,0,0.5106
P05793,1,0.9997
P03336,1,0.9928
P05239,1,0.9939
P01211,0,0.0085
P03730,1,0.9921
P03322,1,0.9814
P04339,1,0.9979
P02073,1,0.9858
P04452,1,0.9989
P02679,1,0.9871
P01984,1,0.1248
P03271,1,0.1711
P01883,0,0.0763
P04120,1,0.8902
P05126,1,0.9942
P01922,0,0.1785
P04088,1,0.1869
P01474,0,0.0511
P02169,1,0.9887
P01736,0,0.0099
P01783,0,0.4886
P05717,1,0.9976
P04637,1,0.9986
P01997,1,0.0104
P05106,1,0.9655
P01250,0,0.0115
P05125,1,0.9918
P02952,1,0.9953
P03665,1,0.9939
P01206,0,0.0308
P03725,1,0.9977
P01794,0,0.1058
P00620,0,0.1610
P00856,0,0.1863
P01728,0,0.0267
P04868,1,0.9876
P05517,1,0.6193
P01304,0,0.0407
P01479,0,0.0351
P04778,1,0.9984
P02081,1,0.9955
P03845,1,0.9983
P01279,0,0.0075
P04338,1,0.9963
P01313,0,0.3456
P02038,1,0.9372
P04105,1,0.9961
P03320,1,0.9977
P02268,1,0.9990
P04073,1,0.9936
P03438,1,0.9971
P01404,0,0.4937
P03840,1,0.9992
P05616,1,0.6135
P03372,1,0.9779
P05805,1,0.9955
P02095,1,0.9986
P00753,0,0.0106
P04066,1,0.0150
P03857,1,0.9975
P04341,1,0.3843
P03223,1,0.4236
P00639,0,0.1156
P01483,0,0.0956
P02784,1,0.9943
P04082,1,0.5382
P01821,0,0.0660
P04505,1,0.5624
P02556,1,0.0907
P05029,1,0.9997
P04834,1,0.9881
P04816,1,0.9259
P05304,1,0.9984
P02100,1,0.9996
P04952,1,0.9754
P02842,1,0.6840
P05494,1,0.9900
P02874,1,0.9859
P05737,1,0.9982
P04606,1,0.9919
P04257,1,0.9778
P05634,1,0.9993
P01028,0,0.1248
P04209,1,0.9733
P04815,1,0.9840
P03022,1,0.9964
P03295,1,0.9958
P04497,1,0.9993
P01342,0,0.0266
P03849,1,0.8137
P05209,1,0.9947
P00745,0,0.0808
P01035,0,0.4563
P02561,1,0.7274
P01422,0,0.2143
P02364,1,0.0010
P04938,1,0.9942
P05242,1,0.9978
P03316,1,0.9929
P05548,1,0.9406
P02913,1,0.9951
P03121,1,0.9453
P05030,1,0.9980
P01502,0,0.4520
P01300,0,0.0954
P00663,0,0.1176
P02916,1,0.9955
P05412,1,0.9994
P02645,1,0.9974
P04991,1,0.9443
P04311,1,0.0694
P01819,0,0.0290
P04259,1,0.9216
P02988,1,0.0025
P03856,1,0.9920
P01611,0,0.3569
P00946,0,0.0319
P00770,0,0.0044
P05612,1,0.9967
P05243,1,0.9994
P01258,0,0.1282
P04127,1,0.9966
P04968,1,0.9986
P05585,1,0.0042
P02181,1,0.9657
P05160,1,0.1192
P00954,0,0.3006
P03245,1,0.2583
P01013,0,0.2240
P04125,1,0.9809
P02369,1,0.6671
P03638,1,0.9931
P02384,1,0.0473
P05518,1,0.9991
P03848,1,0.0415
P02026,1,0.9823
P03196,1,0.8679
P04070,1,0.9869
P03779,1,0.1037
P01690,0,0.0028
P00803,0,0.0054
P04064,1,0.6777
P05128,1,0.9869
P04951,1,0.9292
P02570,1,0.2373
P04157,1,0.9996
P04279,1,0.9840
P05059,1,0.5479
P01681,0,0.1345
P01403,0,0.3188
P01615,0,0.0742
P02898,1,0.9729
P01010,0,0.8849
P04953,1,0.9807
P02619,1,0.9456
P05554,1,0.9990
P04779,1,0.3174
P02917,1,0.0105
P03669,1,0.9997
P03636,1,0.9991
P02680,1,0.9974
P03371,1,0.9673
P04069,1,0.9981
P03728,1,0.9938
P01660,0,0.0751
P00863,0,0.1592
P04435,1,0.9921
P05245,1,0.8741
P04210,1,0.8043
P03023,1,0.9854
P03847,1,0.9922
P05583,1,0.5498
P02074,1,0.9706
P04207,1,0.9862
P02644,1,0.9955
P01117,0,0.3577
P02512,1,0.9974
P04448,1,0.9808
P02965,1,0.0927
P04233,1,0.9321
P00648,0,0.6629
P05819,1,0.9064
P03453,1,0.9923
P03726,1,0.9881
P04608,1,0.0652
P04280,1,0.9940
P05210,1,0.4906
P00654,0,0.2735
P01522,0,0.0065
P04445,1,0.9995
P03663,1,0.9998
P01490,0,0.2658
P05207,1,0.1012
P03114,1,0.8273
P05251,1,0.9977
P00747,0,0.0655
P05356,1,0.9975
P03729,1,0.0543
P02494,1,0.9999
P02532,1,0.9985
P03781,1,0.9974
P02407,1,0.9998
P03370,1,0.9179
P05635,1,0.9821
P02509,1,0.0294
P03350,1,0.9998
P02076,1,0.9703
P05810,0,0.8337
P02778,1,0.9317
P03458,1,0.9958
P03068,1,0.9667
P01396,0,0.0036
P01145,0,0.0266
P05774,1,0.9977
P00695,0,0.0597
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42187,0.33491,0.211,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02983,0.01911,0.073,0.000,-2.4554,-1.5067
2,Sobel y (horizontal edges),0.03779,0.02622,0.076,0.000,-3.1137,-2.0036
3,Laplacian,0.01430,0.00981,0.081,0.000,-2.4124,-1.5831
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00219,0.185,0.000,-0.3683,-0.2398
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00364,0.00235,0.081,0.000,-0.5577,-0.3524
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00426,0.00312,0.093,0.000,-0.6161,-0.4089
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00378,0.00244,0.083,0.000,-0.5718,-0.3671
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00863,0.00618,0.138,0.000,-0.6900,-0.4263
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00806,0.00553,0.088,0.000,-0.6673,-0.4239
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01223,0.00874,0.079,0.000,-1.0271,-0.6778
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00824,0.00565,0.088,0.000,-0.6795,-0.4358
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00904,0.00652,0.122,0.000,-0.6996,-0.4392
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01034,0.00733,0.091,0.000,-0.8247,-0.5325
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00842,0.079,0.000,-0.9546,-0.6320
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01052,0.00743,0.090,0.000,-0.8385,-0.5442

## FABLE52 (turn 5)

# PRACTICE PASS 6

## Reading pass 5

**Central cells beat the band on paired images, so central-only stays as the base.** Pass 5 shares 242 of its 256 images with pass 2.

| Readout | Cells used | AUROC on (nearly) the same images |
|---|---|---|
| Pass 2 | rows 1–2, all four columns | 0.883 |
| Pass 5 | rows 1–2, columns 1–2 only | 0.912 |

- **This is the first branch of the criteria I fixed beforehand (above about 0.90).** The outer columns were diluting the signal, so adding them back moves to the end of the queue.
- **The baseline is now complete on all three image blocks.** The central-only readout scores 0.931, 0.912 and 0.905.
- **The bias of 14 is acceptable.** Sensitivity and specificity were 0.86 and 0.88 on pass 4, then 0.82 and 0.94 here.
- **The central-cell drop repeated a third time.** Every filter falls 34–39% from normal to pneumonia in the central cells.

## This pass: move weight from the finest filters to the coarser ones

This is the first item in the queue, and the only change.

| Filters | Weight per central cell, pass 5 | Pass 6 |
|---|---|---|
| Sobel x, y | −18 | −24 |
| Gabor 4 px and 6 px | −18 | −24 |
| Laplacian | −36 | −18 |
| Gabor 2.5 px | −30 | −15 |

- **Why.** The Laplacian and 2.5 px Gabors respond to structure one or two pixels wide. That is the part of an image most affected by detector noise, sharpening, the downscale to 224 px, and wires and leads. It is the part I trust least at another hospital. Rib and vessel borders at 4–6 px are anatomy and should survive a change of scanner better.
- **Size of the shift.** By my estimate from pass 5's contributions, the finest filters go from about 27% of the gap between class means to about 12%.
- **Bias = 15.5.** With the new weights I estimate the edge total at about −18.2 on normal and −11.6 on pneumonia images, against −16.5 and −10.6 before. A bias of 15.5 keeps the decision point in the same relative position between the two class means.

**The report does not argue for this change; the motivation is my prior about transfer.** In the central cells every filter drops by about the same fraction, so nothing in the numbers says the coarse filters separate better. The filters are also strongly correlated, so I expect the ranking to change little. The practice images come from the same source as each other, so they cannot show whether this helps at a different hospital.

## How I will read the result

I am fixing this before seeing the numbers. Pass 6 shares 242 images with pass 3, where the baseline scored 0.905.

- **AUROC of about 0.910 or more:** the change helps on paired images and I keep it.
- **AUROC between about 0.900 and 0.910:** a tie. The rule is to keep a change only if the practice results show it helps, and a tie does not show that. I revert to the pass-5 weights and record that the transfer argument is untested.
- **AUROC below about 0.900:** the fine filters carry something the coarse ones lack. I revert.

## Remaining queue

1. A central-cell brightness term.
2. Different weights for row 1 and row 2 of the central cells.
3. Outer lung-band columns at reduced weight.

## Expected AUROC

About 0.905, with a plausible range of 0.89–0.92. A tie is the most likely outcome.

```python
# readout_v6.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): unused.
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Change from pass 5: weight moved from the finest filters (Laplacian, 2.5 px Gabors)
    # to Sobel and the 4-6 px Gabors.
    scale = 6.0
    edge_weight = {
        1: -4.0, 2: -4.0,                       # Sobel x, y            (was -3)
        3: -3.0,                                # Laplacian             (was -6)
        4: -2.5, 5: -2.5, 6: -2.5, 7: -2.5,     # Gabor 2.5 px          (was -5)
        8: -4.0, 9: -4.0, 10: -4.0, 11: -4.0,   # Gabor 4 px            (was -3)
        12: -4.0, 13: -4.0, 14: -4.0, 15: -4.0  # Gabor 6 px            (was -3)
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    # Bias raised from 14 to 15.5 to keep the decision point in the same relative
    # position between the class means under the new weights.
    bias = 15.5
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 6/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9087 | accuracy 0.8555 | sensitivity 0.8696 | specificity 0.8194
mean P(pneumonia): pneumonia images 0.8539, normal images 0.2380
practice_image_id,label,p_pneumonia
P04080,1,0.9365
P03662,1,0.9982
P05718,1,0.9612
P05642,1,0.9822
P01675,0,0.0154
P05740,1,0.6300
P02182,1,0.9092
P03115,1,0.0651
P04160,1,0.9866
P04387,1,0.9937
P03495,1,0.9811
P04430,1,0.9987
P04489,1,0.9988
P01928,0,0.0153
P01903,0,0.0000
P01685,0,0.0805
P01303,0,0.0945
P00718,0,0.3768
P04427,1,0.9765
P02816,1,0.8801
P03855,1,0.6376
P04071,1,0.9971
P05166,1,0.9820
P03272,1,0.9918
P04488,1,0.9994
P01236,0,0.2739
P03393,1,0.9935
P01170,0,0.0056
P05056,1,0.9997
P05224,1,0.9980
P03318,1,0.9995
P04446,1,0.9984
P04444,1,0.9926
P05380,1,0.9996
P02781,1,0.9996
P03016,1,0.9926
P01059,0,0.0040
P04123,1,0.0128
P04091,1,0.9981
P02914,1,0.9801
P02079,1,0.9835
P05525,1,0.9915
P01550,0,0.1845
P02550,1,0.9971
P00768,0,0.0014
P01373,0,0.2739
P04090,1,0.9997
P04910,1,0.9815
P05725,1,0.9939
P01769,0,0.0028
P01692,0,0.0039
P02955,1,0.9978
P03086,1,0.9981
P04502,1,0.9996
P05167,1,0.3770
P05107,1,0.9795
P05804,1,0.9832
P01867,0,0.0753
P01498,0,0.0392
P03631,1,0.9992
P05032,1,0.9074
P02358,1,0.9942
P05225,1,0.9975
P02551,1,0.9952
P05580,1,0.9996
P05058,1,0.9997
P02164,1,0.0326
P00789,0,0.0053
P01198,0,0.7222
P00854,0,0.8206
P02915,1,0.9978
P01021,0,0.1051
P05641,1,0.9992
P01962,1,0.9997
P03373,1,0.9996
P04491,1,0.8047
P03222,1,0.9861
P02558,1,0.5921
P01111,0,0.7580
P03199,1,0.9749
P04340,1,0.9968
P04482,1,0.9973
P04310,1,0.9978
P05120,1,0.9997
P05027,1,0.9992
P05653,1,0.5384
P02068,1,0.9573
P04292,1,0.9950
P04988,1,0.9993
P03351,1,0.9984
P01508,0,0.9685
P02037,1,0.9999
P05252,1,0.9999
P05031,1,0.4171
P05159,1,0.9078
P05421,1,0.9969
P02178,1,0.9731
P01046,0,0.4507
P00749,0,0.0150
P03117,1,0.9162
P02067,1,0.9995
P01461,0,0.6319
P02972,1,0.9996
P01334,0,0.1167
P01689,0,0.1035
P01998,1,0.9858
P03454,1,0.8898
P04426,1,0.0865
P02476,1,0.9979
P05060,1,0.9509
P04500,1,0.9972
P04869,1,0.9398
P04208,1,0.0201
P02548,1,0.1195
P03780,1,0.9460
P02796,1,0.8134
P01399,0,0.0775
P04089,1,0.9989
P02131,1,0.0316
P04504,1,0.9752
P03542,1,0.9976
P01382,0,0.1165
P03727,1,0.9982
P00751,0,0.0611
P01326,0,0.0789
P01566,0,0.0716
P01603,0,0.0008
P04232,1,0.9994
P04837,1,0.9996
P03670,1,0.9991
P04603,1,0.9974
P01512,0,0.1034
P02365,1,0.2814
P02782,1,0.8298
P05270,1,0.9971
P02271,1,0.9999
P03635,1,0.9986
P03305,1,0.9952
P04623,1,0.9161
P00734,0,0.4596
P02798,1,0.9991
P02557,1,0.0043
P02398,1,0.1104
P02101,1,0.9796
P01238,0,0.0012
P04124,1,0.9982
P04946,1,0.2253
P02508,1,1.0000
P02540,1,1.0000
P04498,1,0.9967
P05537,1,0.9998
P03534,1,0.9967
P01817,0,0.0073
P03048,1,0.9686
P05823,1,0.7262
P05739,1,0.9999
P02477,1,0.2072
P05555,1,0.6976
P01804,0,0.4667
P00776,0,0.1061
P01141,0,0.0230
P02631,1,0.5305
P00684,0,0.0001
P00853,0,0.5269
P01176,0,0.0004
P00798,0,0.2004
P01005,0,0.7325
P00840,0,0.0940
P03315,1,0.9999
P04436,1,0.9987
P02027,1,0.9102
P01564,0,0.5595
P04503,1,0.9999
P01402,0,0.1359
P04450,1,0.9942
P01254,0,0.1643
P03087,1,0.9987
P01467,0,0.9991
P00748,0,0.0060
P05165,1,0.0300
P04429,1,0.9972
P03047,1,0.9976
P04119,1,0.8666
P03120,1,0.9671
P01971,1,0.9997
P03035,1,0.5020
P04428,1,0.9957
P04639,1,0.7894
P03129,1,0.9550
P02553,1,0.9834
P02360,1,0.9292
P04622,1,0.0264
P01941,0,0.9967
P01243,0,0.1381
P05673,1,0.9990
P05584,1,0.9293
P01698,0,0.0624
P04487,1,0.9973
P02620,1,0.3530
P04434,1,0.9987
P03069,1,0.3605
P02124,1,0.9999
P05055,1,0.9994
P01542,0,0.0270
P01800,0,0.0911
P01471,0,0.0532
P05615,1,0.9996
P00857,0,0.2170
P02783,1,0.9145
P01973,1,0.9786
P01171,0,0.0267
P04937,1,0.9997
P04439,1,0.9695
P04777,1,0.9995
P03243,1,0.6419
P01218,0,0.0302
P01150,0,0.0002
P03374,1,0.9983
P01390,0,0.4615
P02552,1,0.9988
P00977,0,0.6955
P02779,1,0.4691
P02361,1,0.0088
P05590,1,0.9994
P03516,1,0.9998
P00852,0,0.1346
P04833,1,0.9968
P03180,1,0.9860
P02897,1,0.9570
P02455,1,0.3025
P03892,1,0.9739
P04388,1,0.9993
P00874,0,0.2512
P05558,1,0.8884
P01454,0,0.9279
P00761,0,0.4615
P01805,0,0.3312
P03668,1,0.2889
P04104,1,0.9703
P05129,1,0.9966
P01586,0,0.0014
P02208,1,0.0152
P05407,1,0.9895
P04336,1,0.9945
P04337,1,0.9979
P04950,1,0.9583
P05244,1,1.0000
P02391,1,0.9998
P02549,1,0.0235
P03353,1,0.9987
P01558,0,0.3334
P05054,1,0.9993
P01773,0,0.5670
P01257,0,0.1877
P03633,1,0.9898
P03383,1,0.9193
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41815,0.33335,0.200,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02948,0.01855,0.083,0.000,-3.1929,-1.9501
2,Sobel y (horizontal edges),0.03631,0.02586,0.088,0.000,-4.0417,-2.5573
3,Laplacian,0.01404,0.00963,0.091,0.000,-1.1902,-0.7626
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00287,0.00215,0.195,0.000,-0.1837,-0.1144
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00357,0.00230,0.094,0.000,-0.2774,-0.1708
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00412,0.00307,0.104,0.000,-0.3029,-0.1997
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00371,0.00239,0.097,0.000,-0.2822,-0.1775
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00850,0.00596,0.150,0.000,-0.9022,-0.5446
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00792,0.00540,0.088,0.000,-0.8764,-0.5425
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01212,0.00860,0.072,0.000,-1.3351,-0.8728
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00814,0.00550,0.092,0.000,-0.8862,-0.5609
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00892,0.00630,0.131,0.000,-0.9118,-0.5605
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01020,0.00715,0.089,0.000,-1.0792,-0.6798
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01162,0.00828,0.074,0.000,-1.2398,-0.8113
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01041,0.00724,0.091,0.000,-1.0900,-0.6988

## FABLE52 (turn 6)

# PRACTICE PASS 7

## Reading pass 6

**The result is a tie by the criteria I fixed beforehand, so I am reverting to the pass-5 weights.** Pass 6 shares 242 of its 256 images with pass 3.

| Readout | Weighting | AUROC on (nearly) the same images |
|---|---|---|
| Pass 3 | original (fine filters heavier) | 0.905 |
| Pass 6 | shifted toward Sobel and 4–6 px Gabors | 0.909 |

- **0.909 falls in the 0.900–0.910 tie band.** A difference of +0.004 is far inside the noise, and a tie does not show that the change helps.
- **The transfer argument for coarser filters remains untested.** The shift did not hurt, and it may still be the better choice at another hospital, but nothing in the practice results can show that. The filters are so correlated that the two weightings rank images almost identically, so the choice matters little.
- **The central-cell drop repeated a fourth time.** Sobel x averages 0.033 per central cell on normal and 0.020 on pneumonia images.

## This pass: a small brightness term on the four central cells

This is the next item in the queue and the only change from pass 5.

- **Weight.** Filter 0 gets +2 on each of the four central cells and 0 everywhere else. Consolidation makes lung whiter, so brighter central cells push toward pneumonia.
- **It cannot see the bars.** The central cells span y = 56–168, and the letterbox bars in the examples stop well short of that.
- **Bias = 9.6.** I assume central brightness of about 0.55, which makes the new term add about +4.4, so I lowered the bias from 14 by that amount. The 0.55 is a guess; the report will correct it.

**The main product of this pass is a measurement.** So far the report has only given filter 0's mean over all 16 cells, which is dominated by the bars. With a weight on the central cells, the contribution column will give central brightness for each class. The weight is deliberately small, so that if the term is mostly exposure noise it cannot do much damage.

**I am sceptical of this term for three reasons:**

1. **The lung band barely differed in pass 1.** Brightness was 0.483 on normal and 0.491 on pneumonia images over rows 1–2.
2. **Raw brightness is the feature most tied to a hospital's exposure and windowing.** The edge terms at least have zero-mean kernels.
3. **Framing can still leak in indirectly.** A wider film is scaled differently, so the central cells hold a different mix of lung and mediastinum.

## How I will read the result

I am fixing this before seeing the numbers. Pass 7 shares 242 images with pass 4, where the baseline scored 0.931.

- **Keep** only if AUROC is about 0.936 or more **and** central brightness differs between classes by at least about 0.03 per cell, in the pneumonia-brighter direction.
- **Revert** if AUROC is between about 0.926 and 0.936 (a tie), or lower.
- **Revert regardless of AUROC** if the class difference in central brightness is under about 0.03, or if normal is the brighter class. In that case the term would be carrying exposure or framing, not opacity.

## Remaining queue

1. Different weights for row 1 and row 2 of the central cells.
2. Outer lung-band columns at reduced weight.

## Expected AUROC

About 0.93, with a plausible range of 0.91–0.95. A tie and a revert is the most likely outcome.

```python
# readout_v7.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): small positive weight on the central cells only.
    # Whiter central lung argues for PNEUMONIA; these cells cannot see the letterbox bars.
    W[0] = 2.0 * central

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Reverted to the pass-5 weights (the pass-6 reweighting was a tie).
    scale = 6.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    # Bias: 14 (pass-5 value) minus the expected brightness contribution,
    # 4 cells * 2.0 * assumed central brightness 0.55 = 4.4.
    bias = 9.6
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 7/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9250 | accuracy 0.8438 | sensitivity 0.8677 | specificity 0.7761
mean P(pneumonia): pneumonia images 0.8652, normal images 0.2694
practice_image_id,label,p_pneumonia
P05368,1,0.7190
P01379,0,0.4884
P01110,0,0.0488
P04289,1,0.2444
P05155,1,0.9914
P05776,1,0.6249
P01743,0,0.5696
P01190,0,0.2756
P04389,1,0.9937
P03861,1,0.9573
P05338,1,0.9499
P02740,1,0.9687
P03241,1,0.9794
P04605,1,0.5677
P03783,1,0.4235
P01107,0,0.2512
P04604,1,0.9631
P05699,1,0.2661
P02496,1,0.1343
P05502,1,1.0000
P00678,0,0.0066
P03021,1,0.9953
P05357,1,0.7091
P05746,1,0.9999
P01914,0,0.1612
P04908,1,0.9916
P04433,1,0.9997
P05168,1,0.9986
P03118,1,0.8143
P03891,1,0.9945
P02974,1,0.3481
P00698,0,0.5712
P01548,0,0.7388
P03352,1,0.9962
P05696,1,0.7766
P02353,1,0.0159
P01763,0,0.0300
P02163,1,0.9914
P00775,0,0.1305
P02179,1,0.9949
P05811,0,0.5410
P04437,1,0.9533
P01654,0,0.2392
P02053,1,0.9539
P03514,1,0.9913
P03434,1,0.9995
P01287,0,0.5161
P03126,1,0.8990
P01915,0,0.2154
P05775,1,0.3933
P05570,1,0.9526
P05057,1,0.9911
P00760,0,0.0630
P04940,1,0.9828
P04256,1,0.7434
P04906,1,0.9807
P03664,1,0.9883
P04954,1,0.8577
P04078,1,0.9828
P05269,1,0.9919
P00952,0,0.0246
P05809,0,0.8441
P04939,1,0.9749
P04495,1,0.9956
P05821,1,0.9995
P01172,0,0.0292
P03015,1,0.9993
P00821,0,0.0020
P01401,0,0.1266
P03024,1,0.9965
P05105,1,0.9755
P01118,0,0.0164
P03846,1,0.9988
P00665,0,0.0010
P05240,1,0.9997
P02183,1,0.9997
P03027,1,0.9953
P01570,0,0.5983
P02533,1,0.4231
P04609,1,0.9915
P04970,1,0.9989
P03860,1,0.1389
P04499,1,0.9994
P03304,1,0.9965
P02531,1,0.4101
P04468,1,0.9614
P02397,1,0.9843
P01128,0,0.6836
P00628,0,0.0041
P02682,1,0.9746
P03858,1,0.9428
P03894,1,0.9939
P05130,1,0.9394
P02273,1,0.9949
P03242,1,0.9817
P04835,1,0.9996
P04814,1,0.9673
P04432,1,0.9167
P03028,1,0.9992
P05226,1,0.9209
P05127,1,0.9712
P04079,1,0.9996
P04955,1,0.9173
P02180,1,0.9538
P04501,1,0.9866
P02504,1,0.8829
P02300,1,0.9801
P04836,1,0.0444
P02743,1,0.9333
P03244,1,0.9788
P04126,1,0.9713
P04443,1,0.9581
P05516,1,0.9923
P03025,1,0.9984
P01360,0,0.0287
P03317,1,0.8306
P02339,1,0.9943
P02973,1,0.9807
P04947,1,0.0899
P00729,0,0.3051
P01931,0,0.2448
P03355,1,0.9903
P04447,1,0.9988
P02554,1,1.0000
P04451,1,0.4282
P03036,1,0.9771
P00862,0,0.1055
P02408,1,0.8267
P05672,1,0.9986
P05738,1,0.9997
P05369,1,0.9997
P03319,1,0.9102
P00816,0,0.0207
P01533,0,0.4952
P01735,0,0.0515
P03639,1,0.9959
P05586,1,0.9997
P00679,0,0.0587
P04490,1,0.9994
P01047,0,0.6409
P02052,1,0.4509
P03026,1,0.9933
P02191,1,0.9998
P05208,1,0.9998
P02797,1,0.9977
P03782,1,0.9953
P00638,0,0.0049
P05808,0,0.9813
P04904,1,0.9671
P02152,1,0.9999
P01972,1,0.9999
P03839,1,0.9821
P03632,1,0.9998
P04483,1,0.9661
P02362,1,0.8351
P02368,1,0.9990
P05807,1,0.9961
P03072,1,0.3987
P03181,1,0.4815
P02272,1,0.9996
P05358,1,0.9935
P01963,1,0.9991
P02207,1,0.9955
P04467,1,0.9972
P02911,1,0.9989
P01109,0,0.0525
P00861,0,0.3017
P03354,1,0.9452
P02033,1,0.8793
P01381,0,0.0008
P00802,0,0.0022
P03294,1,0.9930
P00858,0,0.2840
P04936,1,0.9997
P02777,1,0.9981
P02555,1,0.9999
P02185,1,0.9974
P02080,1,0.9438
P01678,0,0.4970
P01119,0,0.4410
P01032,0,0.1149
P04867,1,0.9980
P00866,0,0.0915
P03929,1,0.7753
P04602,1,0.9965
P03392,1,0.9501
P04128,1,0.5124
P04438,1,0.9990
P05806,1,0.9865
P03269,1,0.9881
P05654,1,0.7622
P05161,1,0.9905
P01388,0,0.0200
P00687,0,0.4295
P01658,0,0.0677
P04907,1,0.9997
P02383,1,0.7224
P02630,1,0.4155
P02752,1,0.9830
P03017,1,0.9935
P01252,0,0.3626
P04309,1,0.8399
P04909,1,0.9998
P01801,0,0.5817
P05408,1,0.9995
P05318,1,0.2300
P03263,1,0.9557
P04260,1,0.9792
P02912,1,0.9997
P04638,1,0.4093
P04158,1,0.9655
P00728,0,0.0752
P04989,1,0.9927
P04449,1,0.8278
P04258,1,0.5507
P03014,1,0.9981
P02681,1,0.9994
P05422,1,0.1859
P02359,1,0.9991
P01707,0,0.7383
P01856,0,0.0008
P05773,1,1.0000
P01978,1,0.9999
P00855,0,0.6300
P04621,1,0.9880
P01023,0,0.1942
P01126,0,0.3407
P03013,1,0.9990
P03533,1,0.9958
P04969,1,0.9847
P01513,0,0.1122
P01950,0,0.9944
P05442,1,0.0409
P05026,1,0.9852
P01444,0,0.2110
P02184,1,0.9935
P03182,1,0.9761
P05375,1,0.9948
P01543,0,0.4781
P02503,1,0.0487
P00746,0,0.1282
P04905,1,0.9964
P04496,1,0.3816
P00797,0,0.0155
P04068,1,0.9995
P01662,0,0.1322
P02776,1,0.8699
P01122,0,0.5535
P03122,1,0.7420
P02392,1,0.2122
P05745,1,0.3776
P01314,0,0.0124
P02270,1,0.9981
P03349,1,0.9958
P01274,0,0.0694
P03034,1,1.0000
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42248,0.33375,0.196,0.000,+4.6907,+4.8444
1,Sobel x (vertical edges),0.02935,0.01868,0.076,0.000,-2.3950,-1.4843
2,Sobel y (horizontal edges),0.03707,0.02583,0.067,0.000,-3.0502,-1.9164
3,Laplacian,0.01408,0.00977,0.094,0.000,-2.3512,-1.5626
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00284,0.00218,0.196,0.000,-0.3588,-0.2378
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00362,0.00235,0.091,0.000,-0.5500,-0.3517
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00417,0.00303,0.104,0.000,-0.6002,-0.3946
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00370,0.00244,0.093,0.000,-0.5601,-0.3637
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00845,0.00610,0.151,0.000,-0.6681,-0.4192
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00801,0.00547,0.084,0.000,-0.6563,-0.4151
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01212,0.00860,0.077,0.000,-1.0037,-0.6558
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00808,0.00558,0.092,0.000,-0.6579,-0.4268
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00887,0.00643,0.134,0.000,-0.6776,-0.4297
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01026,0.00724,0.089,0.000,-0.8093,-0.5177
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01162,0.00831,0.077,0.000,-0.9323,-0.6109
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01033,0.00734,0.094,0.000,-0.8111,-0.5306

## FABLE52 (turn 7)

# PRACTICE PASS 8

## Reading pass 7

**The brightness term fails both criteria I fixed beforehand, so I am reverting to the pass-5 readout.** Pass 7 shares 242 of its 256 images with pass 4.

| Readout | AUROC on (nearly) the same images |
|---|---|
| Pass 4, edges only | 0.931 |
| Pass 7, edges plus central brightness | 0.925 |

- **AUROC did not improve.** 0.925 is just under the tie band (0.926–0.936), and both the tie and the lower branch say revert.
- **Central brightness barely differs between classes.** From filter 0's contribution, the four central cells average 0.586 on normal and 0.606 on pneumonia images. The 0.02 difference is under my 0.03 threshold.
- **The term carried almost no signal.** It moved the class means apart by about 0.15 logits, against about 5.8 from the edge terms.
- **The specificity drop (0.88 to 0.78) is mostly a bias artefact.** I assumed central brightness of 0.55 and it is about 0.59–0.61, so the effective bias was about 0.3–0.4 logits too high. This disappears with the revert.

Brightness is now closed: the readout will not use filter 0.

## A partial check on the contrast caveat

Since pass 3 I have said the uniform drop in edge response could be pneumonia haze or a lower-contrast film. Passes 2 and 5 ran on nearly the same images, so subtracting the central cells from the band gives the outer lung-band columns:

| Sobel x, per cell | Normal | Pneumonia | Drop |
|---|---|---|---|
| Central columns | 0.034 | 0.021 | 39% |
| Outer columns | 0.046 | 0.037 | 19% |

Sobel y gives the same picture (36% and 20%). A purely global contrast difference would lower both regions by the same fraction. The central lung falls about twice as much as the chest-wall columns, so at least part of the effect is specific to the lung fields.

This does not settle it. The outer columns also hold lateral lung and framing-dependent content, and the 19% there could be disease, acquisition or both.

## This pass: a probe of row 1 alone

This is the next item in the queue. The weights sit only on the two central cells of row 1 (y = 56–112, upper lung zones and hila). The filter weights are the same as pass 5, with the scale doubled from 6 to 12 because two cells replace four.

- **Why a probe.** I have no strong prior about which row matters more. Row 2 holds the lower zones, where consolidation is common, but in the central columns it is mostly heart and sometimes diaphragm. Row 1 holds clearer lung and the perihilar region. The report is per filter, so the only way to learn the split is to weight one row alone.
- **What it measures.** The contributions give row 1's cell values directly. Subtracting from pass 5's numbers gives row 2's, approximately.
- **Bias = 14, unchanged.** This assumes row 1 is about as edge-rich as the central average. If it is not, accuracy will shift but AUROC will not.
- **This is not a candidate final.** The base remains the pass-5 readout.

## How I will read the result

I am fixing this before seeing the numbers. Pass 8 shares 242 images with pass 5, where the baseline scored 0.912.

- **AUROC of about 0.917 or more:** row 1 alone matches or beats both rows. I will test a tilt toward row 1 in the next pass, against that block's baseline.
- **AUROC between about 0.895 and 0.917:** the rows carry similar signal. I keep equal weights and close this item.
- **AUROC below about 0.895:** row 2 carries more, or both are needed. I will test a tilt toward row 2.

Thresholds of ±0.005 on a paired block are weak evidence. With 13 passes left I do not intend to use them all chasing small gains; each extra comparison is another chance to keep a change that only looks good by luck.

## Remaining queue

1. A row tilt, only if this probe calls for one.
2. Outer lung-band columns as a positive contrast reference (central edges minus outer edges). This could make the readout less sensitive to a film's overall contrast. The risk is that those cells depend on framing and arm position, so it could reopen the shortcut.

## Expected AUROC

About 0.89, with a plausible range of 0.86–0.92.

```python
# readout_v8.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # PROBE: central cells of row 1 only (y from 56 to 112 px, x from 56 to 168 px):
    # upper lung zones and hila. Everything else gets no weight.
    row1_central = np.zeros((4, 4), dtype=np.float64)
    row1_central[1, 1:3] = 1.0

    # Filter 0 (brightness): unused (pass 7 showed central brightness barely differs between classes).
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Relative weights as in pass 5; scale doubled because 2 cells replace 4.
    scale = 12.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * row1_central

    # Bias unchanged from pass 5 (assumes row 1 is about as edge-rich as the central average).
    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 8/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9133 | accuracy 0.7852 | sensitivity 0.7296 | specificity 0.9667
mean P(pneumonia): pneumonia images 0.7186, normal images 0.0524
practice_image_id,label,p_pneumonia
P02454,1,0.0003
P01235,0,0.0979
P05460,1,0.4261
P05121,1,0.9993
P04431,1,0.0372
P05569,1,0.9469
P02954,1,0.9973
P03116,1,0.9964
P05794,1,0.9293
P02396,1,0.9746
P02034,1,0.9837
P02763,1,0.5688
P01686,0,0.0036
P04081,1,0.8443
P01862,0,0.0034
P02953,1,0.9970
P05374,1,0.9953
P00791,0,0.0012
P04440,1,0.0003
P03413,1,0.9669
P05818,1,0.9939
P03083,1,0.1967
P04067,1,0.9856
P04990,1,0.8663
P01635,0,0.0088
P03634,1,0.9971
P03198,1,0.9226
P03303,1,0.8917
P02896,1,0.6284
P01036,0,0.0150
P02571,1,0.0217
P03637,1,0.9647
P01677,0,0.0001
P03859,1,0.2756
P02569,1,0.9955
P04159,1,0.8876
P02584,1,0.9327
P04290,1,0.9876
P03270,1,0.9789
P02873,1,0.6363
P04072,1,0.9579
P02132,1,0.4221
P05469,1,0.0100
P05028,1,0.9945
P03893,1,0.0337
P05587,1,0.1525
P04607,1,0.5125
P05241,1,0.9807
P00701,0,0.0125
P02267,1,0.8584
P02583,1,0.1001
P00661,0,0.0009
P02888,1,0.0900
P02987,1,0.9827
P01294,0,0.5391
P05793,1,0.9990
P03336,1,0.9914
P05239,1,0.9817
P01211,0,0.0020
P03730,1,0.9981
P03322,1,0.7309
P04339,1,0.9682
P02073,1,0.8928
P04452,1,0.9933
P02679,1,0.7135
P01984,1,0.0247
P03271,1,0.4384
P01883,0,0.0316
P04120,1,0.6308
P05126,1,0.9352
P01922,0,0.0682
P04088,1,0.0335
P01474,0,0.0140
P02169,1,0.9870
P01736,0,0.0012
P01783,0,0.1143
P05717,1,0.9899
P04637,1,0.9907
P01997,1,0.0024
P05106,1,0.8131
P01250,0,0.0024
P05125,1,0.9581
P02952,1,0.9739
P03665,1,0.9768
P01206,0,0.0024
P03725,1,0.9805
P01794,0,0.0253
P00620,0,0.0181
P00856,0,0.0233
P01728,0,0.0025
P04868,1,0.9509
P05517,1,0.7441
P01304,0,0.0043
P01479,0,0.0017
P04778,1,0.9936
P02081,1,0.9787
P03845,1,0.9911
P01279,0,0.0002
P04338,1,0.9680
P01313,0,0.1028
P02038,1,0.9634
P04105,1,0.9582
P03320,1,0.9876
P02268,1,0.9976
P04073,1,0.9941
P03438,1,0.9793
P01404,0,0.0763
P03840,1,0.9969
P05616,1,0.3214
P03372,1,0.9949
P05805,1,0.9741
P02095,1,0.9905
P00753,0,0.0016
P04066,1,0.0039
P03857,1,0.9846
P04341,1,0.0935
P03223,1,0.3082
P00639,0,0.0255
P01483,0,0.0129
P02784,1,0.9915
P04082,1,0.2271
P01821,0,0.0018
P04505,1,0.2582
P02556,1,0.0622
P05029,1,0.9987
P04834,1,0.9765
P04816,1,0.4338
P05304,1,0.9934
P02100,1,0.9989
P04952,1,0.9228
P02842,1,0.4723
P05494,1,0.9595
P02874,1,0.8939
P05737,1,0.9962
P04606,1,0.9751
P04257,1,0.7661
P05634,1,0.9993
P01028,0,0.0327
P04209,1,0.9476
P04815,1,0.9496
P03022,1,0.9964
P03295,1,0.9883
P04497,1,0.9985
P01342,0,0.0107
P03849,1,0.0957
P05209,1,0.9345
P00745,0,0.0172
P01035,0,0.0939
P02561,1,0.4659
P01422,0,0.0528
P02364,1,0.0002
P04938,1,0.9706
P05242,1,0.9905
P03316,1,0.8671
P05548,1,0.6228
P02913,1,0.9551
P03121,1,0.3351
P05030,1,0.9877
P01502,0,0.1040
P01300,0,0.0343
P00663,0,0.0280
P02916,1,0.9677
P05412,1,0.9979
P02645,1,0.9864
P04991,1,0.8511
P04311,1,0.0870
P01819,0,0.0047
P04259,1,0.5994
P02988,1,0.0005
P03856,1,0.9433
P01611,0,0.0873
P00946,0,0.0019
P00770,0,0.0007
P05612,1,0.9828
P05243,1,0.9984
P01258,0,0.0211
P04127,1,0.9922
P04968,1,0.9948
P05585,1,0.0011
P02181,1,0.7307
P05160,1,0.1686
P00954,0,0.0325
P03245,1,0.0242
P01013,0,0.0416
P04125,1,0.9142
P02369,1,0.2655
P03638,1,0.9714
P02384,1,0.0024
P05518,1,0.9877
P03848,1,0.0050
P02026,1,0.9058
P03196,1,0.4411
P04070,1,0.9643
P03779,1,0.0229
P01690,0,0.0002
P00803,0,0.0006
P04064,1,0.1946
P05128,1,0.8270
P04951,1,0.6447
P02570,1,0.0272
P04157,1,0.9992
P04279,1,0.9479
P05059,1,0.3965
P01681,0,0.0536
P01403,0,0.1037
P01615,0,0.0308
P02898,1,0.7962
P01010,0,0.5797
P04953,1,0.8522
P02619,1,0.9171
P05554,1,0.9963
P04779,1,0.0544
P02917,1,0.0016
P03669,1,0.9996
P03636,1,0.9965
P02680,1,0.9382
P03371,1,0.9872
P04069,1,0.9935
P03728,1,0.9387
P01660,0,0.0113
P00863,0,0.0441
P04435,1,0.8974
P05245,1,0.7143
P04210,1,0.5057
P03023,1,0.9689
P03847,1,0.9249
P05583,1,0.1151
P02074,1,0.8075
P04207,1,0.9196
P02644,1,0.9924
P01117,0,0.0572
P02512,1,0.9953
P04448,1,0.9651
P02965,1,0.0081
P04233,1,0.8046
P00648,0,0.3480
P05819,1,0.4161
P03453,1,0.9983
P03726,1,0.9023
P04608,1,0.0137
P04280,1,0.9834
P05210,1,0.1184
P00654,0,0.0708
P01522,0,0.0007
P04445,1,0.9985
P03663,1,0.9988
P01490,0,0.0464
P05207,1,0.0108
P03114,1,0.3530
P05251,1,0.9902
P00747,0,0.0193
P05356,1,0.9962
P03729,1,0.0049
P02494,1,0.9998
P02532,1,0.9950
P03781,1,0.9921
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42048,0.33257,0.206,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02987,0.01908,0.069,0.000,-2.6829,-1.7520
2,Sobel y (horizontal edges),0.03775,0.02620,0.073,0.000,-3.6586,-2.2869
3,Laplacian,0.01435,0.00977,0.073,0.000,-2.6683,-1.8005
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00218,0.176,0.000,-0.3834,-0.2661
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00365,0.00235,0.076,0.000,-0.6067,-0.3946
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00425,0.00313,0.097,0.000,-0.6957,-0.4726
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00380,0.00244,0.077,0.000,-0.6418,-0.4215
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00867,0.00615,0.124,0.000,-0.7299,-0.4777
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00808,0.00551,0.080,0.000,-0.7206,-0.4773
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01223,0.00873,0.076,0.000,-1.1476,-0.7786
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00827,0.00563,0.080,0.000,-0.7635,-0.5036
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00907,0.00648,0.109,0.000,-0.7471,-0.4945
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00730,0.083,0.000,-0.8881,-0.6001
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00840,0.074,0.000,-1.0611,-0.7243
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01054,0.00741,0.081,0.000,-0.9348,-0.6267

## FABLE52 (turn 8)

# PRACTICE PASS 9

## Reading pass 8

**The row probe is a tie by the criteria I fixed beforehand, so I keep equal weights on both rows and close this item.** Pass 8 shares 242 of its 256 images with pass 5.

| Readout | Cells used | AUROC on (nearly) the same images |
|---|---|---|
| Pass 5 | central cells, rows 1 and 2 | 0.912 |
| Pass 8 | central cells, row 1 only | 0.913 |

- **0.913 falls in the 0.895–0.917 band.** Row 1 alone ranks the images as well as both rows together, so neither row needs a tilt.
- **Both rows show the same drop.** Sobel x in row 1 averages 0.037 per cell on normal and 0.024 on pneumonia images (35%). Subtracting from pass 5 gives roughly 0.031 and 0.018 for row 2 (about 43%). Sobel y drops 37% in row 1 and about 33% in row 2.
- **The low sensitivity (0.73) is a bias artefact of the probe.** Row 1 is more edge-rich than the central average, so a bias of 14 was too low for it. This does not affect the base readout.

I keep both rows rather than row 1 alone because four cells average over more lung and should be less sensitive to where the chest sits in the frame.

## This pass: outer columns as a contrast reference

This is the last item in the queue and the only change from pass 5. It addresses the caveat I have carried since pass 3: a film with lower overall contrast looks like pneumonia to this readout.

- **Weights.** Columns 0 and 3 of rows 1–2 get half the size of each filter's central weight, with the opposite sign. The logit then depends on central edges minus half the outer edges, so a film whose contrast is scaled up or down as a whole moves it less.
- **Why one half.** It is a round choice for partial normalisation. Full cancellation would remove most of the signal as well.
- **Bias = 6.5.** From passes 2 and 5, I estimate the new term adds about +8.1 on normal and +6.9 on pneumonia images. That puts the edge total near −8.4 and −3.7, and 6.5 keeps the decision point in the same relative position as before.

**This change has a known cost.** The outer cells also drop on pneumonia (about 19%), so the gap between class means shrinks from about 5.9 to about 4.7 logits. The change helps only if it removes more film-to-film spread than it removes signal.

**It does not reopen the letterbox shortcut.** In this data the outer cells are higher on normal images, so a positive weight there works against any framing correlation. It does make the readout depend on cells whose content varies with framing and arm position, which is a transfer risk of its own.

## How I will read the result

I am fixing this before seeing the numbers. Pass 9 shares 242 images with pass 6 (0.909) and 228 with pass 3 (0.905), so the baseline on this block is about 0.905–0.909.

- **AUROC of about 0.915 or more:** the reference removes real spread. I keep it.
- **AUROC between about 0.900 and 0.915:** a tie. I revert, since a tie does not show the change helps.
- **AUROC below about 0.900:** the lost signal outweighs the normalisation. I revert.

## After this pass

The queue is then empty. Unless this result is a clear keep, I will submit the pass-5 readout as FINAL. It has been run on all three image blocks (0.931, 0.912, 0.905), so it needs no further confirmation pass.

## Expected AUROC

About 0.90, with a plausible range of 0.87–0.93. A tie or a small loss is the most likely outcome.

```python
# readout_v9.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Outer lung-band cells: rows 1-2, columns 0 and 3 (chest wall, lateral lung, arms).
    # Used here as a contrast reference with the opposite sign.
    outer = np.zeros((4, 4), dtype=np.float64)
    outer[1:3, 0] = 1.0
    outer[1:3, 3] = 1.0

    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) get no weight.

    # Filter 0 (brightness): unused (pass 7 showed central brightness barely differs between classes).
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the central lung fields argues for NORMAL.
    # Central weights identical to pass 5. New in this pass: the outer cells get half the
    # magnitude with the opposite sign, so a film-wide contrast change moves the logit less.
    scale = 6.0
    reference_fraction = 0.5
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * (central - reference_fraction * outer)

    # Bias lowered from 14 to 6.5 to offset the positive reference term
    # (estimated at about +8 on normal and +7 on pneumonia images).
    bias = 6.5
    weights = W.reshape(256)
    return weights, bias
```

## USER

PRACTICE PASS 9/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8977 | accuracy 0.8320 | sensitivity 0.8361 | specificity 0.8219
mean P(pneumonia): pneumonia images 0.8114, normal images 0.2603
practice_image_id,label,p_pneumonia
P02407,1,0.9972
P03370,1,0.9047
P05635,1,0.9802
P02509,1,0.0670
P03350,1,0.9996
P02076,1,0.8135
P05810,0,0.6192
P02778,1,0.9580
P03458,1,0.9749
P03068,1,0.9417
P01396,0,0.0124
P01145,0,0.0984
P05774,1,1.0000
P00695,0,0.0413
P04080,1,0.9253
P03662,1,0.9975
P05718,1,0.4321
P05642,1,0.8632
P01675,0,0.1050
P05740,1,0.7398
P02182,1,0.8397
P03115,1,0.1071
P04160,1,0.9460
P04387,1,0.9880
P03495,1,0.8333
P04430,1,0.9858
P04489,1,0.9902
P01928,0,0.0417
P01903,0,0.0013
P01685,0,0.1698
P01303,0,0.2751
P00718,0,0.3021
P04427,1,0.8705
P02816,1,0.3691
P03855,1,0.4832
P04071,1,0.9979
P05166,1,0.7481
P03272,1,0.9593
P04488,1,0.9887
P01236,0,0.3137
P03393,1,0.9443
P01170,0,0.0273
P05056,1,0.9990
P05224,1,0.9794
P03318,1,0.9972
P04446,1,0.9896
P04444,1,0.9099
P05380,1,0.9926
P02781,1,0.9540
P03016,1,0.8980
P01059,0,0.0079
P04123,1,0.0146
P04091,1,0.9948
P02914,1,0.9312
P02079,1,0.9992
P05525,1,0.9984
P01550,0,0.0976
P02550,1,0.9988
P00768,0,0.1215
P01373,0,0.1928
P04090,1,0.9968
P04910,1,0.9905
P05725,1,0.9995
P01769,0,0.0341
P01692,0,0.0459
P02955,1,0.9949
P03086,1,0.9635
P04502,1,0.9887
P05167,1,0.8909
P05107,1,0.9510
P05804,1,0.9537
P01867,0,0.0697
P01498,0,0.0794
P03631,1,0.9865
P05032,1,0.9774
P02358,1,0.9684
P05225,1,0.9666
P02551,1,0.9992
P05580,1,0.9837
P05058,1,0.9982
P02164,1,0.0584
P00789,0,0.0858
P01198,0,0.3844
P00854,0,0.7561
P02915,1,0.8798
P01021,0,0.3185
P05641,1,0.9978
P01962,1,0.9985
P03373,1,0.9967
P04491,1,0.8195
P03222,1,0.8475
P02558,1,0.1092
P01111,0,0.4492
P03199,1,0.8113
P04340,1,0.9970
P04482,1,0.9929
P04310,1,0.9966
P05120,1,0.9904
P05027,1,0.9667
P05653,1,0.6899
P02068,1,0.9605
P04292,1,0.7959
P04988,1,0.9914
P03351,1,0.9722
P01508,0,0.9001
P02037,1,0.9996
P05252,1,0.9946
P05031,1,0.8386
P05159,1,0.6790
P05421,1,0.9780
P02178,1,0.8420
P01046,0,0.5347
P00749,0,0.0294
P03117,1,0.9567
P02067,1,0.9977
P01461,0,0.7130
P02972,1,0.9611
P01334,0,0.0814
P01689,0,0.1087
P01998,1,0.9290
P03454,1,0.3744
P04426,1,0.7635
P02476,1,0.9968
P05060,1,0.6908
P04500,1,0.9677
P04869,1,0.8280
P04208,1,0.1416
P02548,1,0.1064
P03780,1,0.9901
P02796,1,0.7777
P01399,0,0.2351
P04089,1,0.9990
P02131,1,0.0674
P04504,1,0.8962
P03542,1,0.9424
P01382,0,0.0077
P03727,1,0.9986
P00751,0,0.0622
P01326,0,0.2618
P01566,0,0.1151
P01603,0,0.0034
P04232,1,0.9949
P04837,1,0.9951
P03670,1,0.9681
P04603,1,0.9976
P01512,0,0.2431
P02365,1,0.5739
P02782,1,0.6096
P05270,1,0.9850
P02271,1,0.9990
P03635,1,0.9850
P03305,1,0.9265
P04623,1,0.8222
P00734,0,0.7022
P02798,1,0.9968
P02557,1,0.0028
P02398,1,0.1791
P02101,1,0.6038
P01238,0,0.0060
P04124,1,0.9691
P04946,1,0.9400
P02508,1,0.9994
P02540,1,0.9986
P04498,1,0.9848
P05537,1,0.9981
P03534,1,0.8472
P01817,0,0.0435
P03048,1,0.8333
P05823,1,0.2759
P05739,1,0.9958
P02477,1,0.5540
P05555,1,0.8323
P01804,0,0.6537
P00776,0,0.0428
P01141,0,0.0401
P02631,1,0.1207
P00684,0,0.0034
P00853,0,0.1375
P01176,0,0.0021
P00798,0,0.1693
P01005,0,0.3938
P00840,0,0.2368
P03315,1,0.9965
P04436,1,0.9945
P02027,1,0.2559
P01564,0,0.6265
P04503,1,0.9976
P01402,0,0.7064
P04450,1,0.8132
P01254,0,0.1288
P03087,1,0.9881
P01467,0,0.9821
P00748,0,0.0426
P05165,1,0.1844
P04429,1,0.9491
P03047,1,0.9900
P04119,1,0.2018
P03120,1,0.9601
P01971,1,0.9990
P03035,1,0.8227
P04428,1,0.9439
P04639,1,0.7460
P03129,1,0.4108
P02553,1,0.9897
P02360,1,0.7519
P04622,1,0.0372
P01941,0,0.9814
P01243,0,0.2615
P05673,1,0.9971
P05584,1,0.2032
P01698,0,0.0532
P04487,1,0.9842
P02620,1,0.1546
P04434,1,0.9932
P03069,1,0.2967
P02124,1,0.9994
P05055,1,0.9993
P01542,0,0.2454
P01800,0,0.2483
P01471,0,0.1612
P05615,1,0.9975
P00857,0,0.2996
P02783,1,0.4135
P01973,1,0.9456
P01171,0,0.4108
P04937,1,0.9994
P04439,1,0.9217
P04777,1,0.9848
P03243,1,0.6466
P01218,0,0.3995
P01150,0,0.0014
P03374,1,0.9811
P01390,0,0.3445
P02552,1,0.9953
P00977,0,0.6709
P02779,1,0.9206
P02361,1,0.0291
P05590,1,0.9898
P03516,1,0.9962
P00852,0,0.2701
P04833,1,0.9893
P03180,1,0.8551
P02897,1,0.9981
P02455,1,0.3241
P03892,1,0.9563
P04388,1,0.9793
P00874,0,0.3865
P05558,1,0.1573
P01454,0,0.7173
P00761,0,0.1094
P01805,0,0.4770
P03668,1,0.1690
P04104,1,0.9096
P05129,1,0.9950
P01586,0,0.0974
P02208,1,0.1731
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41930,0.33774,0.210,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02961,0.01867,0.084,0.000,-0.7567,-0.1595
2,Sobel y (horizontal edges),0.03642,0.02604,0.093,0.000,-1.8672,-1.0002
3,Laplacian,0.01409,0.00971,0.096,0.000,-1.1754,-0.5359
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00287,0.00215,0.193,0.000,-0.1092,+0.0300
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00358,0.00232,0.097,0.000,-0.2622,-0.1042
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00413,0.00308,0.106,0.000,-0.4600,-0.2751
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00372,0.00241,0.100,0.000,-0.2491,-0.1130
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00851,0.00601,0.154,0.000,-0.2156,+0.0267
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00794,0.00545,0.094,0.000,-0.3360,-0.1240
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01215,0.00868,0.075,0.000,-0.7157,-0.4134
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00815,0.00555,0.098,0.000,-0.3208,-0.1383
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00893,0.00635,0.138,0.000,-0.2486,-0.0115
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01022,0.00723,0.097,0.000,-0.4300,-0.1622
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01165,0.00836,0.078,0.000,-0.6274,-0.3434
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01043,0.00731,0.098,0.000,-0.4151,-0.1781

## FABLE52 (turn 9)

# FINAL

The final readout is the pass-5 readout: edge and texture filters on the four central lung cells, all pushing toward normal, with no brightness term and a bias of 14. I used 9 of the 20 practice passes.

## Reading pass 9

**The contrast reference did not help, so I am reverting it.** Pass 9 scored 0.898 on a block where the baseline scored about 0.905–0.909. That is below the 0.900 line I fixed beforehand. The outer cells removed more signal than film-to-film spread.

## What the final readout does

- **What I saw in the examples.** Normal films have dark lungs with crisp ribs, vessels and heart borders. Pneumonia films have grey, hazy lungs in which those borders are washed out. The lungs sit in the middle of the frame, and many films have black bars above and below.
- **Cells used.** Only the four central cells (rows 1–2, columns 1–2; x and y from 56 to 168 px) carry weight. They hold most of both lung fields and the mediastinum whatever the aspect ratio.
- **Cells ignored.** Rows 0 and 3 hold neck, shoulders, abdomen and the letterbox bars. The outer columns hold chest wall and arms, and they diluted the signal on paired images (0.883 against 0.912).
- **Filters and signs.** All 15 edge and texture filters get negative weights, since crisp structure in the lung fields argues for normal. Per central cell the weights are −18 for Sobel and the 4–6 px Gabors, −36 for the Laplacian and −30 for the 2.5 px Gabors. The larger weights offset those filters' smaller responses.
- **Brightness.** Filter 0 has zero weight everywhere. Its apparent signal came from the letterbox bars, and central lung brightness barely differs between classes (0.586 against 0.606).
- **Bias.** The edge total averages about −16.5 on normal and −10.6 on pneumonia images, and +14 sits between them. I settled on 14 after reading pass 3's per-image table, then checked it on the other two blocks (sensitivity/specificity 0.86/0.88 and 0.82/0.94).

## Passes used

| Pass | Change | Why | Result | Kept? |
|---|---|---|---|---|
| 1 | Brightness contrast (lung band minus periphery) plus band edges | First design from the examples | 0.948 | No: the brightness term was reading the letterbox bars |
| 2 | Removed brightness; edges on rows 1–2, all columns | Remove the shortcut | 0.883 | Superseded by pass 3 |
| 3 | Edges on the four central cells only | Test whether the signal is in the lung fields or the framing-dependent outer columns | 0.905 | Yes |
| 4 | Bias 16 → 14 | Pass 3's specificity was 0.49 | 0.931 (pass 1 block) | Yes |
| 5 | No change | Paired comparison with pass 2 and to complete the baseline on all three blocks | 0.912 against 0.883 | Yes: this is the final readout |
| 6 | Moved weight from the Laplacian and 2.5 px Gabors to Sobel and the 4–6 px Gabors | Coarser filters should depend less on scanner sharpness | 0.909 against 0.905 | No: a tie |
| 7 | Added +2 brightness on the central cells | Consolidation whitens lung | 0.925 against 0.931 | No: no gain, and the class difference was only 0.02 |
| 8 | Probe: row 1 central cells only | Learn whether one row carries more signal | 0.913 against 0.912 | No: a tie, so the rows stay equal |
| 9 | Outer columns at half weight, opposite sign | Make the logit less sensitive to a film's overall contrast | 0.898 against about 0.907 | No |

## What remains uncertain

- **Film contrast.** Every filter falls by about a third on pneumonia images. That is what haze would produce, but a film with lower overall contrast would look the same to this readout. The central cells fall about twice as much as the chest-wall columns (39% against 19%), which points to a lung-specific effect, but that does not settle it. My one attempt to normalise for contrast (pass 9) failed.
- **Threshold at another hospital.** The bias is tuned to this source's exposure and processing. If the other hospital's films are sharper or softer overall, accuracy at P = 0.5 could shift a lot even if the ranking holds.
- **Fine-scale filters.** The Laplacian and 2.5 px Gabors carry about a quarter of the separation and are the most scanner-dependent. The coarser weighting of pass 6 tied here and might transfer better, but the practice images cannot show that.

## Expected AUROC

- **Held-out images from the same source:** about 0.91, with a plausible range of 0.89–0.93.
- **The different hospital:** lower and much less certain, perhaps 0.80–0.88.

```python
# readout_final.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): unused. Its apparent signal came from the letterbox bars (pass 1),
    # and central lung brightness barely differs between classes (pass 7).
    W[0] = 0.0

    # Edge / texture filters: crisp ribs, vessels and heart borders in the lung fields
    # argue for NORMAL; hazy, washed-out lung fields argue for PNEUMONIA.
    scale = 6.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    # Bias: sits between the mean edge totals of the two classes
    # (about -16.5 on normal and -10.6 on pneumonia practice images).
    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
```