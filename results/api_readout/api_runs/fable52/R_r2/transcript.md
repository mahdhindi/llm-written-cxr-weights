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

## What I saw in the examples

- **Pneumonia lungs are grey and low-contrast.** In examples 03, 06, 10, 15 and 16 the lung fields are hazy and the ribs barely stand out. Example 06 also has a dense consolidation that erases the heart and diaphragm outlines.
- **Normal lungs are dark and crisp.** In 02, 04, 05, 08, 11 and 13 the lungs are nearly black, with sharp white rib stripes and a clean heart border.
- **Some cases will be hard.** Pneumonia examples 09 and 07 look contrasty, much like normals.
- **The lungs sit in the middle two grid rows.** They fill rows 1 and 2 of the 4 × 4 grid. The spine is on the boundary between columns 1 and 2, and the heart is mainly in row 2, column 2.
- **Black bars are a hospital artefact, not anatomy.** Several pneumonia films are wide and get bars at top and bottom, while the normals are nearly square. The bars change brightness and create a strong artificial edge in rows 0 and 3. This will not hold at another hospital, so I give rows 0 and 3 zero weight on every filter.

## Design (version 1)

All weight is on the 8 cells of rows 1–2, shaped by a lung mask with slightly less weight on the heart cell.

| Filters | Sign | Why | Column emphasis |
|---|---|---|---|
| 0 brightness | + | Air-space opacity makes lung fields brighter | Lung mask only |
| 2 Sobel y; 6, 10, 14 horizontal Gabors | − (largest weights) | These detect rib edges and rib stripes against dark lung; haze lowers them | Lung mask only |
| 5, 9, 13 "/" Gabors | − | Sloping ribs, same reasoning | Image-left lung (columns 0–1) |
| 7, 11, 15 "\" Gabors | − | Sloping ribs, same reasoning | Image-right lung (columns 2–3) |
| 1 Sobel x | − | Fires on the right chest wall to lung border and the left heart border to lung; pneumonia blurs both | Columns 0 and 2 |
| 3 Laplacian; 4, 8, 12 vertical Gabors | − (small) | Same contrast argument, but less certain | Vertical Gabors: lateral columns 0 and 3 |

The 2.5 px Gabors (4–7) get little weight because pixel-scale texture is mostly noise.

**Scale.** For each filter I guessed a typical lung-cell value `t` and chose a strength `a`, the logit contribution on a typical image. The weights are `a / t` times the normalised mask.

**Bias.** The bias cancels the sum of the typical contributions, plus +0.3 because pneumonia is usually the more common class in such collections. My guesses for `t` are rough, so accuracy at P = 0.5 may be off in this pass; the ranking does not depend on it.

**What I will check in the report.** Every filter has non-zero weight on the lung cells, so its per-class contribution shows me whether its lung-cell response has the sign I assumed.

**Predicted AUROC for this pass:** about 0.80. That is a guess; I have not run anything.

```python
# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid: rows 1-2 only (rows 0 and 3 hold neck/shoulders/abdomen
    # and any black letterbox bars, so they get zero weight). Heart cell (row 2, col 2) reduced.
    lung = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.8, 1.0, 1.0, 0.8],
        [0.9, 1.0, 0.7, 0.9],
        [0.0, 0.0, 0.0, 0.0],
    ])

    flat   = np.array([1.0, 1.0, 1.0, 1.0])   # no column preference
    left   = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right  = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    lateral = np.array([1.3, 0.7, 0.7, 1.3])  # vertical lines: lateral chest wall / rib arcs
    sobx   = np.array([1.3, 0.6, 1.3, 0.8])   # right chest-wall border (col 0), left heart border (col 2)

    # filter: (typical lung-cell value t [guess], strength a in logits on a typical image, column profile)
    design = {
        0:  (0.500, +5.0, flat),     # brightness: hazy/opacified lungs are brighter -> pneumonia
        1:  (0.020, -1.0, sobx),     # Sobel x: sharp chest-wall and heart borders -> normal
        2:  (0.030, -2.0, flat),     # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),     # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, lateral),  # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),     # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),     # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),    # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, lateral),  # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),     # Gabor 4 px, "/" lines (sloping ribs, image-left lung)
        10: (0.012, -1.0, flat),     # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),    # Gabor 4 px, "\" lines (sloping ribs, image-right lung)
        12: (0.010, -0.3, lateral),  # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),     # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),     # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),    # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    total_typical = 0.0
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask                     # typical image (all lung cells = t) contributes a
        weights[f * 16:(f + 1) * 16] = w.reshape(16)
        total_typical += a

    # Bias: cancel the typical-image contribution, plus a small positive prior for pneumonia.
    bias = -total_typical + 0.3
    return weights, float(bias)
```

## USER

PRACTICE PASS 1/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8723 | accuracy 0.7773 | sensitivity 0.7330 | specificity 0.9077
mean P(pneumonia): pneumonia images 0.6578, normal images 0.1790
practice_image_id,label,p_pneumonia
P03118,1,0.4734
P03891,1,0.7233
P02974,1,0.1881
P00698,0,0.5131
P01548,0,0.6587
P03352,1,0.8584
P05696,1,0.5104
P02353,1,0.0296
P01763,0,0.0427
P02163,1,0.8511
P00775,0,0.0962
P02179,1,0.7369
P05811,0,0.2958
P04437,1,0.2766
P01654,0,0.1020
P02053,1,0.7461
P03514,1,0.8644
P03434,1,0.9688
P01287,0,0.1933
P03126,1,0.5319
P01915,0,0.1140
P05775,1,0.1484
P05570,1,0.6660
P05057,1,0.6541
P00760,0,0.0322
P04940,1,0.7581
P04256,1,0.2634
P04906,1,0.6515
P03664,1,0.2291
P04954,1,0.2471
P04078,1,0.7587
P05269,1,0.5792
P00952,0,0.0245
P05809,0,0.5936
P04939,1,0.6749
P04495,1,0.8835
P05821,1,0.9828
P01172,0,0.0312
P03015,1,0.9088
P00821,0,0.0087
P01401,0,0.0301
P03024,1,0.9012
P05105,1,0.5572
P01118,0,0.1562
P03846,1,0.8779
P00665,0,0.0068
P05240,1,0.9838
P02183,1,0.9644
P03027,1,0.8473
P01570,0,0.8487
P02533,1,0.0612
P04609,1,0.9464
P04970,1,0.8171
P03860,1,0.0663
P04499,1,0.9781
P03304,1,0.9463
P02531,1,0.0254
P04468,1,0.5053
P02397,1,0.3841
P01128,0,0.1412
P00628,0,0.0146
P02682,1,0.5331
P03858,1,0.6138
P03894,1,0.8945
P05130,1,0.8055
P02273,1,0.7822
P03242,1,0.5112
P04835,1,0.9559
P04814,1,0.7454
P04432,1,0.3968
P03028,1,0.9710
P05226,1,0.5591
P05127,1,0.6610
P04079,1,0.9761
P04955,1,0.0862
P02180,1,0.4070
P04501,1,0.7788
P02504,1,0.6296
P02300,1,0.6269
P04836,1,0.0084
P02743,1,0.7247
P03244,1,0.4691
P04126,1,0.5778
P04443,1,0.5403
P05516,1,0.5143
P03025,1,0.9612
P01360,0,0.0181
P03317,1,0.3463
P02339,1,0.8274
P02973,1,0.8867
P04947,1,0.0545
P00729,0,0.0746
P01931,0,0.0545
P03355,1,0.8076
P04447,1,0.9306
P02554,1,0.9933
P04451,1,0.0481
P03036,1,0.8152
P00862,0,0.0522
P02408,1,0.4657
P05672,1,0.9437
P05738,1,0.9811
P05369,1,0.9736
P03319,1,0.3839
P00816,0,0.0259
P01533,0,0.3672
P01735,0,0.0745
P03639,1,0.9096
P05586,1,0.9752
P00679,0,0.1562
P04490,1,0.9761
P01047,0,0.3353
P02052,1,0.1064
P03026,1,0.7335
P02191,1,0.9934
P05208,1,0.9826
P02797,1,0.8125
P03782,1,0.4455
P00638,0,0.0263
P05808,0,0.9254
P04904,1,0.6222
P02152,1,0.9923
P01972,1,0.9556
P03839,1,0.8274
P03632,1,0.9880
P04483,1,0.7275
P02362,1,0.5458
P02368,1,0.9324
P05807,1,0.9045
P03072,1,0.1508
P03181,1,0.1344
P02272,1,0.9780
P05358,1,0.8485
P01963,1,0.9218
P02207,1,0.5104
P04467,1,0.8586
P02911,1,0.9663
P01109,0,0.1160
P00861,0,0.0754
P03354,1,0.5624
P02033,1,0.1480
P01381,0,0.0013
P00802,0,0.0213
P03294,1,0.9381
P00858,0,0.1553
P04936,1,0.9871
P02777,1,0.8905
P02555,1,0.9855
P02185,1,0.8414
P02080,1,0.4267
P01678,0,0.3231
P01119,0,0.1254
P01032,0,0.1019
P04867,1,0.9145
P00866,0,0.0759
P03929,1,0.1308
P04602,1,0.7103
P03392,1,0.7976
P04128,1,0.3374
P04438,1,0.9592
P05806,1,0.8869
P03269,1,0.5884
P05654,1,0.6407
P05161,1,0.7383
P01388,0,0.0025
P00687,0,0.2573
P01658,0,0.0335
P04907,1,0.9767
P02383,1,0.5453
P02630,1,0.3159
P02752,1,0.8693
P03017,1,0.8332
P01252,0,0.1340
P04309,1,0.2337
P04909,1,0.9782
P01801,0,0.1691
P05408,1,0.9636
P05318,1,0.0749
P03263,1,0.6651
P04260,1,0.5610
P02912,1,0.9789
P04638,1,0.2150
P04158,1,0.7829
P00728,0,0.1337
P04989,1,0.7498
P04449,1,0.3778
P04258,1,0.0479
P03014,1,0.9465
P02681,1,0.9396
P05422,1,0.0748
P02359,1,0.9810
P01707,0,0.4917
P01856,0,0.0008
P05773,1,0.9959
P01978,1,0.9866
P00855,0,0.4503
P04621,1,0.8131
P01023,0,0.0405
P01126,0,0.3320
P03013,1,0.9350
P03533,1,0.9203
P04969,1,0.4330
P01513,0,0.2190
P01950,0,0.8860
P05442,1,0.0992
P05026,1,0.8335
P01444,0,0.1101
P02184,1,0.8540
P03182,1,0.8342
P05375,1,0.7924
P01543,0,0.3252
P02503,1,0.0221
P00746,0,0.0959
P04905,1,0.7767
P04496,1,0.0710
P00797,0,0.0058
P04068,1,0.9407
P01662,0,0.0628
P02776,1,0.2702
P01122,0,0.2884
P03122,1,0.3402
P02392,1,0.0991
P05745,1,0.1799
P01314,0,0.0033
P02270,1,0.8182
P03349,1,0.7527
P01274,0,0.1134
P03034,1,0.9979
P02454,1,0.0065
P01235,0,0.2361
P05460,1,0.2346
P05121,1,0.9980
P04431,1,0.0346
P05569,1,0.7155
P02954,1,0.9235
P03116,1,0.9880
P05794,1,0.8567
P02396,1,0.6153
P02034,1,0.9446
P02763,1,0.5631
P01686,0,0.0210
P04081,1,0.1004
P01862,0,0.0541
P02953,1,0.9926
P05374,1,0.9007
P00791,0,0.0968
P04440,1,0.0095
P03413,1,0.4219
P05818,1,0.9612
P03083,1,0.7093
P04067,1,0.7642
P04990,1,0.8158
P01635,0,0.0628
P03634,1,0.9548
P03198,1,0.8617
P03303,1,0.8857
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42770,0.33746,0.193,0.000,+4.8287,+4.9243
1,Sobel x (vertical edges),0.02972,0.01866,0.066,0.000,-1.9751,-1.4257
2,Sobel y (horizontal edges),0.03748,0.02584,0.060,0.000,-2.5845,-1.7665
3,Laplacian,0.01429,0.00974,0.080,0.000,-1.0562,-0.7750
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00218,0.180,0.000,-0.1901,-0.1782
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00366,0.00234,0.079,0.000,-0.2548,-0.1812
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00419,0.00304,0.104,0.000,-0.2589,-0.1829
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00377,0.00243,0.079,0.000,-0.2600,-0.1844
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00858,0.00610,0.136,0.000,-0.4339,-0.3775
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00809,0.00547,0.076,0.000,-0.6138,-0.4479
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01221,0.00860,0.074,0.000,-0.9547,-0.6703
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00819,0.00557,0.081,0.000,-0.6148,-0.4508
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00899,0.00643,0.122,0.000,-0.3365,-0.2886
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00724,0.082,0.000,-0.7061,-0.5289
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00831,0.073,0.000,-0.9541,-0.6905
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01047,0.00734,0.084,0.000,-0.7050,-0.5315

## FABLE52 (turn 1)

**PRACTICE PASS 2**

## What the pass 1 report told me

- **All 15 edge and texture filters have the sign I assumed.** Each one's contribution is more negative on normal images. Together they give about −11.9 on normals and −8.7 on pneumonia, a gap of about 3.2 logits.
- **My brightness assumption was wrong.** Lung-cell brightness contributes +4.83 on normals and +4.92 on pneumonia, so it barely differs between classes. It probably mostly tracks exposure, which would add image-to-image noise to the logit without separating the classes.
- **Single filters beat my readout.** Several edge filters, averaged over all 16 cells, separate the classes at about 0.93 on their own (separation 0.06–0.08), while my combined readout reached 0.872. That fits the brightness term being a drag, though the all-cell averages also include rows 0 and 3, which I deliberately exclude.
- **The threshold sat too low.** Sensitivity was 0.73 and specificity 0.91.

## The change in this pass (one change, so the result is interpretable)

1. **Brightness weights set to zero.** If AUROC rises towards 0.93, the lung-cell edge filters carry the signal alone and brightness was noise. If it does not, the opposite idea is worth testing next: brightness as an exposure normaliser, with more weight rather than less.
2. **Bias reset to a constant +10.3.** The brightness offset is gone, and this places the threshold between the two classes' edge contributions.

All edge weights are unchanged from version 1, and rows 0 and 3 still have zero weight.

This pass runs on a different 256 images, so a difference of about ±0.02 in AUROC is within noise.

**Predicted AUROC for this pass:** about 0.91.

```python
# readout_v2.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid: rows 1-2 only (rows 0 and 3 hold neck/shoulders/abdomen
    # and any black letterbox bars, so they get zero weight). Heart cell (row 2, col 2) reduced.
    lung = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.8, 1.0, 1.0, 0.8],
        [0.9, 1.0, 0.7, 0.9],
        [0.0, 0.0, 0.0, 0.0],
    ])

    flat    = np.array([1.0, 1.0, 1.0, 1.0])   # no column preference
    left    = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right   = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    lateral = np.array([1.3, 0.7, 0.7, 1.3])   # vertical lines: lateral chest wall / rib arcs
    sobx    = np.array([1.3, 0.6, 1.3, 0.8])   # right chest-wall border (col 0), left heart border (col 2)

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),     # brightness: REMOVED in v2 (did not separate the classes in lung cells)
        1:  (0.020, -1.0, sobx),     # Sobel x: sharp chest-wall and heart borders -> normal
        2:  (0.030, -2.0, flat),     # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),     # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, lateral),  # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),     # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),     # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),    # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, lateral),  # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),     # Gabor 4 px, "/" lines (sloping ribs, image-left lung)
        10: (0.012, -1.0, flat),     # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),    # Gabor 4 px, "\" lines (sloping ribs, image-right lung)
        12: (0.010, -0.3, lateral),  # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),     # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),     # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),    # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: a constant chosen so the decision threshold sits between the edge-energy level
    # of crisp (normal) and hazy (pneumonia) lungs now that the brightness term is gone.
    bias = 10.3
    return weights, float(bias)
```

## USER

PRACTICE PASS 2/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8810 | accuracy 0.8125 | sensitivity 0.7949 | specificity 0.8689
mean P(pneumonia): pneumonia images 0.7162, normal images 0.2223
practice_image_id,label,p_pneumonia
P02896,1,0.8318
P01036,0,0.2191
P02571,1,0.0583
P03637,1,0.7665
P01677,0,0.0139
P03859,1,0.3338
P02569,1,0.7631
P04159,1,0.9630
P02584,1,0.9600
P04290,1,0.9810
P03270,1,0.8009
P02873,1,0.6794
P04072,1,0.8963
P02132,1,0.4402
P05469,1,0.0421
P05028,1,0.9746
P03893,1,0.1430
P05587,1,0.2762
P04607,1,0.6863
P05241,1,0.9623
P00701,0,0.5692
P02267,1,0.8827
P02583,1,0.6412
P00661,0,0.0563
P02888,1,0.3814
P02987,1,0.9580
P01294,0,0.5623
P05793,1,0.9434
P03336,1,0.9275
P05239,1,0.9576
P01211,0,0.0112
P03730,1,0.9727
P03322,1,0.6137
P04339,1,0.9408
P02073,1,0.8650
P04452,1,0.9511
P02679,1,0.7765
P01984,1,0.4077
P03271,1,0.0898
P01883,0,0.2866
P04120,1,0.5629
P05126,1,0.9636
P01922,0,0.1223
P04088,1,0.0398
P01474,0,0.0744
P02169,1,0.9229
P01736,0,0.0350
P01783,0,0.2000
P05717,1,0.9682
P04637,1,0.9687
P01997,1,0.0177
P05106,1,0.7694
P01250,0,0.1039
P05125,1,0.9692
P02952,1,0.9621
P03665,1,0.9244
P01206,0,0.0296
P03725,1,0.9520
P01794,0,0.1508
P00620,0,0.6092
P00856,0,0.3293
P01728,0,0.0119
P04868,1,0.6973
P05517,1,0.0810
P01304,0,0.0537
P01479,0,0.0501
P04778,1,0.8674
P02081,1,0.9914
P03845,1,0.9556
P01279,0,0.0395
P04338,1,0.8311
P01313,0,0.5335
P02038,1,0.8990
P04105,1,0.9891
P03320,1,0.9559
P02268,1,0.9737
P04073,1,0.9703
P03438,1,0.9690
P01404,0,0.4942
P03840,1,0.9790
P05616,1,0.5468
P03372,1,0.9286
P05805,1,0.9531
P02095,1,0.9712
P00753,0,0.0409
P04066,1,0.0736
P03857,1,0.9739
P04341,1,0.2419
P03223,1,0.3128
P00639,0,0.0962
P01483,0,0.4210
P02784,1,0.9581
P04082,1,0.2169
P01821,0,0.0561
P04505,1,0.5467
P02556,1,0.0207
P05029,1,0.9926
P04834,1,0.8723
P04816,1,0.2077
P05304,1,0.9850
P02100,1,0.9906
P04952,1,0.8576
P02842,1,0.6074
P05494,1,0.8854
P02874,1,0.9462
P05737,1,0.8888
P04606,1,0.7209
P04257,1,0.7431
P05634,1,0.9422
P01028,0,0.0892
P04209,1,0.7221
P04815,1,0.8446
P03022,1,0.9568
P03295,1,0.9737
P04497,1,0.9774
P01342,0,0.1219
P03849,1,0.5485
P05209,1,0.9112
P00745,0,0.0626
P01035,0,0.3750
P02561,1,0.5214
P01422,0,0.1752
P02364,1,0.3538
P04938,1,0.9071
P05242,1,0.9472
P03316,1,0.8653
P05548,1,0.5896
P02913,1,0.9125
P03121,1,0.7745
P05030,1,0.9856
P01502,0,0.5358
P01300,0,0.1760
P00663,0,0.4347
P02916,1,0.9623
P05412,1,0.9866
P02645,1,0.9368
P04991,1,0.9410
P04311,1,0.1109
P01819,0,0.0316
P04259,1,0.6073
P02988,1,0.0251
P03856,1,0.6735
P01611,0,0.0804
P00946,0,0.2494
P00770,0,0.4493
P05612,1,0.8242
P05243,1,0.9800
P01258,0,0.1236
P04127,1,0.8792
P04968,1,0.9327
P05585,1,0.0018
P02181,1,0.7015
P05160,1,0.3418
P00954,0,0.6068
P03245,1,0.4119
P01013,0,0.4202
P04125,1,0.8019
P02369,1,0.5414
P03638,1,0.9568
P02384,1,0.0610
P05518,1,0.9091
P03848,1,0.0075
P02026,1,0.5869
P03196,1,0.7023
P04070,1,0.9049
P03779,1,0.0836
P01690,0,0.0053
P00803,0,0.0816
P04064,1,0.8646
P05128,1,0.8372
P04951,1,0.8096
P02570,1,0.2027
P04157,1,0.9918
P04279,1,0.9564
P05059,1,0.2193
P01681,0,0.1572
P01403,0,0.1652
P01615,0,0.0958
P02898,1,0.8430
P01010,0,0.8811
P04953,1,0.8559
P02619,1,0.6120
P05554,1,0.8368
P04779,1,0.8768
P02917,1,0.1395
P03669,1,0.9922
P03636,1,0.9869
P02680,1,0.8725
P03371,1,0.7335
P04069,1,0.8574
P03728,1,0.8782
P01660,0,0.0838
P00863,0,0.1705
P04435,1,0.8056
P05245,1,0.8287
P04210,1,0.2703
P03023,1,0.8982
P03847,1,0.7792
P05583,1,0.2141
P02074,1,0.8896
P04207,1,0.8439
P02644,1,0.9845
P01117,0,0.2508
P02512,1,0.9532
P04448,1,0.9663
P02965,1,0.1021
P04233,1,0.5507
P00648,0,0.3174
P05819,1,0.5172
P03453,1,0.8874
P03726,1,0.7993
P04608,1,0.2081
P04280,1,0.6846
P05210,1,0.5469
P00654,0,0.4665
P01522,0,0.1611
P04445,1,0.9860
P03663,1,0.9861
P01490,0,0.2022
P05207,1,0.0465
P03114,1,0.6523
P05251,1,0.9638
P00747,0,0.1972
P05356,1,0.9633
P03729,1,0.1798
P02494,1,0.9912
P02532,1,0.8449
P03781,1,0.9078
P02407,1,0.9926
P03370,1,0.6527
P05635,1,0.7592
P02509,1,0.0917
P03350,1,0.9728
P02076,1,0.9128
P05810,0,0.7198
P02778,1,0.5984
P03458,1,0.9543
P03068,1,0.7520
P01396,0,0.0349
P01145,0,0.0604
P05774,1,0.3275
P00695,0,0.2461
P04080,1,0.6540
P03662,1,0.8410
P05718,1,0.9438
P05642,1,0.8970
P01675,0,0.0512
P05740,1,0.3194
P02182,1,0.6455
P03115,1,0.1449
P04160,1,0.8301
P04387,1,0.8418
P03495,1,0.9120
P04430,1,0.9636
P04489,1,0.9436
P01928,0,0.1119
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42206,0.33318,0.204,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.03006,0.01912,0.072,0.000,-2.0069,-1.4521
2,Sobel y (horizontal edges),0.03772,0.02632,0.078,0.000,-2.6117,-1.8449
3,Laplacian,0.01436,0.00982,0.079,0.000,-1.0639,-0.7872
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00290,0.00219,0.182,0.000,-0.1944,-0.1753
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00366,0.00235,0.080,0.000,-0.2547,-0.1819
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00425,0.00313,0.093,0.000,-0.2629,-0.1909
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00380,0.00245,0.082,0.000,-0.2616,-0.1859
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00869,0.00618,0.137,0.000,-0.4397,-0.3774
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00810,0.00554,0.086,0.000,-0.6125,-0.4550
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01228,0.00875,0.076,0.000,-0.9630,-0.6975
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00829,0.00565,0.087,0.000,-0.6210,-0.4591
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00909,0.00652,0.121,0.000,-0.3397,-0.2903
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01040,0.00733,0.089,0.000,-0.7060,-0.5399
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01177,0.00843,0.077,0.000,-0.9611,-0.7162
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01058,0.00744,0.089,0.000,-0.7131,-0.5431

## FABLE52 (turn 2)

**PRACTICE PASS 3**

## What the pass 2 report told me

- **Dropping brightness is unproven.** AUROC went from 0.872 to 0.881, but on a different 256 images, and that difference is within noise (roughly ±0.025 with about 60 normals). I keep brightness out for now. Pass 4 should cycle back to mostly the pass 1 images, which gives a like-for-like check.
- **The single-filter 0.93 is largely a letterbox artefact.** Pass 1 showed lung-cell brightness is equal in the two classes (about 0.48 and 0.49), yet all-cell brightness is 0.42 on normals and 0.33 on pneumonia. So rows 0 and 3 must average roughly 0.37 on normals and 0.18 on pneumonia. That is the black bars on this hospital's wide pneumonia films, not anatomy.
- **I will not chase that number.** Rows 0 and 3 stay at zero weight, even though using them would very likely raise the practice AUROC. It would not transfer to another hospital.
- **The vertical Gabors are my weakest filters.** For most filters the pneumonia contribution is about 0.71–0.76 of the normal one. For filters 4, 8 and 12, which I concentrated on the lateral columns, it is 0.90, 0.86 and 0.85. Over all cells those same filters have ratios of 0.71–0.75, so the filters are fine and my placement is wrong.
- **Why the lateral columns are poor.** Columns 0 and 3 contain arms, skin edges, side markers and monitoring leads (examples 03 and 06). Their vertical edges do not fade with pneumonia.

## Changes in this pass (each readable on its own rows of the report)

1. **Filters 4, 8, 12 (vertical Gabors): moved from lateral to central columns.** The column profile changes from `[1.3, 0.7, 0.7, 1.3]` to `[0.5, 1.5, 1.5, 0.5]`. Columns 1–2 hold the mediastinal and heart borders and the medial lung, which are the vertical structures pneumonia blurs. I expect their ratio to fall towards 0.75. If it does not, I will revert.
2. **Filter 1 (Sobel x): column 3 reduced from 0.8 to 0.3.** This kernel fires only on bright-left to dark-right transitions. In column 3 the lung to chest-wall border has the opposite polarity and is silent, so what fires there is mostly the skin and arm to background edge. Columns 0 (right chest wall to lung) and 2 (left heart border to lung) keep their emphasis.
3. **Bias raised from 10.3 to 10.7.** The spine's vertical lines will make the vertical-Gabor contribution a little more negative for everyone. Pass 2 also leaned slightly towards specificity (0.87, against sensitivity 0.79).

Everything else is unchanged from version 2.

**Predicted AUROC for this pass:** about 0.88. The changed filters carry only a small share of the logit, so I expect little movement. I will judge this pass by the contribution ratios of filters 1, 4, 8 and 12.

```python
# readout_v3.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid: rows 1-2 only. Rows 0 and 3 hold neck/shoulders/abdomen and the
    # black letterbox bars (a hospital artefact), so they get zero weight. Heart cell (row 2, col 2) reduced.
    lung = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.8, 1.0, 1.0, 0.8],
        [0.9, 1.0, 0.7, 0.9],
        [0.0, 0.0, 0.0, 0.0],
    ])

    flat    = np.array([1.0, 1.0, 1.0, 1.0])   # no column preference
    left    = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right   = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    central = np.array([0.5, 1.5, 1.5, 0.5])   # v3: vertical lines -> mediastinal/heart borders, medial lung
    sobx    = np.array([1.3, 0.6, 1.3, 0.3])   # v3: right chest-wall->lung (col 0), heart->left lung (col 2);
                                               #     col 3 cut (only skin/arm->background fires there)

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),     # brightness: off (lung-cell brightness did not differ between classes)
        1:  (0.020, -1.0, sobx),     # Sobel x: sharp chest-wall and heart borders -> normal
        2:  (0.030, -2.0, flat),     # Sobel y: crisp lower rib edges -> normal
        3:  (0.008, -0.5, flat),     # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, central),  # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),     # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),     # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),    # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, central),  # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),     # Gabor 4 px, "/" lines (sloping ribs, image-left lung)
        10: (0.012, -1.0, flat),     # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),    # Gabor 4 px, "\" lines (sloping ribs, image-right lung)
        12: (0.010, -0.3, central),  # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),     # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),     # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),    # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the edge-energy level of crisp (normal)
    # and hazy (pneumonia) lungs; raised slightly from v2 (see explanation).
    bias = 10.7
    return weights, float(bias)
```

## USER

PRACTICE PASS 3/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8707 | accuracy 0.8047 | sensitivity 0.8516 | specificity 0.6892
mean P(pneumonia): pneumonia images 0.8106, normal images 0.3729
practice_image_id,label,p_pneumonia
P01903,0,0.0019
P01685,0,0.2116
P01303,0,0.2499
P00718,0,0.5904
P04427,1,0.9356
P02816,1,0.9314
P03855,1,0.6813
P04071,1,0.8888
P05166,1,0.9657
P03272,1,0.9390
P04488,1,0.9894
P01236,0,0.4164
P03393,1,0.9521
P01170,0,0.0812
P05056,1,0.9755
P05224,1,0.9792
P03318,1,0.9774
P04446,1,0.9759
P04444,1,0.9684
P05380,1,0.9887
P02781,1,0.9967
P03016,1,0.9664
P01059,0,0.1214
P04123,1,0.2962
P04091,1,0.9376
P02914,1,0.8970
P02079,1,0.3918
P05525,1,0.7207
P01550,0,0.5662
P02550,1,0.7963
P00768,0,0.0088
P01373,0,0.5819
P04090,1,0.9857
P04910,1,0.7291
P05725,1,0.6194
P01769,0,0.0400
P01692,0,0.0388
P02955,1,0.9264
P03086,1,0.9812
P04502,1,0.9926
P05167,1,0.1771
P05107,1,0.8930
P05804,1,0.9042
P01867,0,0.3603
P01498,0,0.2499
P03631,1,0.9868
P05032,1,0.5114
P02358,1,0.9517
P05225,1,0.9754
P02551,1,0.6685
P05580,1,0.9944
P05058,1,0.9805
P02164,1,0.1984
P00789,0,0.0373
P01198,0,0.8386
P00854,0,0.7143
P02915,1,0.9926
P01021,0,0.1902
P05641,1,0.9536
P01962,1,0.9815
P03373,1,0.9811
P04491,1,0.6223
P03222,1,0.9617
P02558,1,0.8782
P01111,0,0.7940
P03199,1,0.9427
P04340,1,0.9004
P04482,1,0.9324
P04310,1,0.9339
P05120,1,0.9924
P05027,1,0.9933
P05653,1,0.4906
P02068,1,0.7375
P04292,1,0.9893
P04988,1,0.9858
P03351,1,0.9844
P01508,0,0.8834
P02037,1,0.9862
P05252,1,0.9964
P05031,1,0.2347
P05159,1,0.8653
P05421,1,0.9641
P02178,1,0.9363
P01046,0,0.4875
P00749,0,0.1599
P03117,1,0.6289
P02067,1,0.9735
P01461,0,0.5610
P02972,1,0.9959
P01334,0,0.4835
P01689,0,0.3897
P01998,1,0.9207
P03454,1,0.9167
P04426,1,0.0664
P02476,1,0.9298
P05060,1,0.9196
P04500,1,0.9762
P04869,1,0.8463
P04208,1,0.0928
P02548,1,0.4479
P03780,1,0.5705
P02796,1,0.6586
P01399,0,0.2340
P04089,1,0.9097
P02131,1,0.2591
P04504,1,0.9294
P03542,1,0.9842
P01382,0,0.7962
P03727,1,0.8959
P00751,0,0.3410
P01326,0,0.1620
P01566,0,0.3115
P01603,0,0.0492
P04232,1,0.9818
P04837,1,0.9861
P03670,1,0.9910
P04603,1,0.8783
P01512,0,0.2514
P02365,1,0.2643
P02782,1,0.8226
P05270,1,0.9616
P02271,1,0.9927
P03635,1,0.9771
P03305,1,0.9727
P04623,1,0.8072
P00734,0,0.3554
P02798,1,0.9579
P02557,1,0.2243
P02398,1,0.2957
P02101,1,0.9771
P01238,0,0.0445
P04124,1,0.9847
P04946,1,0.0647
P02508,1,0.9987
P02540,1,0.9964
P04498,1,0.9504
P05537,1,0.9881
P03534,1,0.9898
P01817,0,0.0981
P03048,1,0.9250
P05823,1,0.8723
P05739,1,0.9948
P02477,1,0.2231
P05555,1,0.4316
P01804,0,0.3688
P00776,0,0.5415
P01141,0,0.2260
P02631,1,0.8504
P00684,0,0.0040
P00853,0,0.8319
P01176,0,0.0325
P00798,0,0.5657
P01005,0,0.8107
P00840,0,0.2082
P03315,1,0.9950
P04436,1,0.9663
P02027,1,0.9646
P01564,0,0.5168
P04503,1,0.9963
P01402,0,0.1085
P04450,1,0.9855
P01254,0,0.4989
P03087,1,0.9760
P01467,0,0.9896
P00748,0,0.0684
P05165,1,0.1072
P04429,1,0.9816
P03047,1,0.9535
P04119,1,0.9537
P03120,1,0.7828
P01971,1,0.9741
P03035,1,0.2690
P04428,1,0.9765
P04639,1,0.6519
P03129,1,0.9714
P02553,1,0.7457
P02360,1,0.8927
P04622,1,0.2634
P01941,0,0.9604
P01243,0,0.2509
P05673,1,0.9630
P05584,1,0.9792
P01698,0,0.3447
P04487,1,0.9597
P02620,1,0.6845
P04434,1,0.9657
P03069,1,0.5660
P02124,1,0.9829
P05055,1,0.9418
P01542,0,0.1006
P01800,0,0.2105
P01471,0,0.2254
P05615,1,0.9789
P00857,0,0.4102
P02783,1,0.9490
P01973,1,0.8819
P01171,0,0.0417
P04937,1,0.9654
P04439,1,0.8797
P04777,1,0.9926
P03243,1,0.5976
P01218,0,0.0502
P01150,0,0.0300
P03374,1,0.9759
P01390,0,0.6043
P02552,1,0.9597
P00977,0,0.5939
P02779,1,0.2189
P02361,1,0.1036
P05590,1,0.9891
P03516,1,0.9904
P00852,0,0.2533
P04833,1,0.9451
P03180,1,0.9631
P02897,1,0.2574
P02455,1,0.4791
P03892,1,0.8589
P04388,1,0.9913
P00874,0,0.3684
P05558,1,0.9690
P01454,0,0.9005
P00761,0,0.8478
P01805,0,0.4024
P03668,1,0.6053
P04104,1,0.8975
P05129,1,0.9240
P01586,0,0.0091
P02208,1,0.0590
P05407,1,0.9590
P04336,1,0.9404
P04337,1,0.9447
P04950,1,0.9230
P05244,1,0.9960
P02391,1,0.9931
P02549,1,0.1596
P03353,1,0.9764
P01558,0,0.5350
P05054,1,0.9847
P01773,0,0.4916
P01257,0,0.3211
P03633,1,0.8785
P03383,1,0.7812
P05368,1,0.8012
P01379,0,0.4724
P01110,0,0.3258
P04289,1,0.3092
P05155,1,0.9627
P05776,1,0.5452
P01743,0,0.6564
P01190,0,0.7116
P04389,1,0.9660
P03861,1,0.6818
P05338,1,0.7120
P02740,1,0.8797
P03241,1,0.9594
P04605,1,0.1483
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41531,0.33242,0.208,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02906,0.01858,0.090,0.000,-1.8558,-1.3069
2,Sobel y (horizontal edges),0.03618,0.02585,0.092,0.000,-2.5406,-1.7691
3,Laplacian,0.01386,0.00964,0.101,0.000,-1.0486,-0.7693
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00282,0.00214,0.202,0.000,-0.1681,-0.1258
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00352,0.00231,0.104,0.000,-0.2500,-0.1798
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00411,0.00308,0.109,0.000,-0.2587,-0.1848
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00366,0.00240,0.106,0.000,-0.2564,-0.1823
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00838,0.00594,0.156,0.000,-0.3841,-0.2738
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00783,0.00540,0.097,0.000,-0.5987,-0.4442
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01203,0.00862,0.080,0.000,-0.9396,-0.6709
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00803,0.00551,0.100,0.000,-0.6091,-0.4444
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00879,0.00628,0.138,0.000,-0.3050,-0.2175
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01008,0.00715,0.098,0.000,-0.6912,-0.5238
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01152,0.00829,0.082,0.000,-0.9391,-0.6876
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01029,0.00725,0.098,0.000,-0.7003,-0.5228

## FABLE52 (turn 3)

**PRACTICE PASS 4**

## What the pass 3 report told me

- **The column changes worked as predicted, so I keep them.** The pneumonia-to-normal contribution ratio of the vertical Gabors fell from 0.85–0.90 to 0.71–0.75 once I moved them to the central columns. Sobel x went from 0.72 to 0.70 after cutting column 3.
- **I misjudged the bias.** I expected the spine to raise the vertical-Gabor contributions, but they fell. With bias 10.7 the threshold sat too far towards pneumonia (sensitivity 0.85, specificity 0.69). The class means of the summed contributions were about −11.5 for normals and −8.3 for pneumonia, so I set the bias to 10.2.
- **AUROC 0.871 is not comparable with earlier passes.** It was on a third set of images. Pass 4 cycles back to 242 of the 256 images from pass 1, so from now on I compare each pass with the one three passes earlier.
- **The signal is one common "lung contrast" factor.** In the lung cells every filter drops by nearly the same share in pneumonia (ratio 0.70–0.76), whatever its orientation or scale. So re-balancing weights among filters will change little. What can still help is where I look and whether I normalise for exposure.

## What this pass tests

All strengths are unchanged from version 3 and brightness stays off. I give two matched filter pairs different regions, so that their report rows show which lung regions carry the signal. The pass 1 ratios with identical masks, on these same images, are the baseline.

| Question | Filters | Region in this pass | Pass 1 baseline ratio |
|---|---|---|---|
| Central or lateral columns for rib signal? | 10 (4 px horizontal) | Columns 1–2 only | 0.70 |
| | 14 (6 px horizontal) | Columns 0 and 3 only | 0.72 |
| Upper or lower lung row? | 9 and 11 (4 px diagonals) | Row 1 only | 0.73 and 0.73 |
| | 13 and 15 (6 px diagonals) | Row 2 only | 0.75 and 0.75 |

- **Central or lateral.** The lateral cells show the clearest ribs on dark lung, but they also hold arms, skin edges and side bars that depend on framing. The central cells are always chest.
- **Upper or lower.** Pneumonia favours the lower and perihilar zones, which would make row 2 better. But the heart and diaphragm take up part of row 2, which would make row 1 better.
- **Brightness verdict.** Pass 1 scored 0.872 with brightness at +10 per unit on nearly the same images. The total weight per region barely changes here, so a clear difference in AUROC mainly reflects removing brightness.

These are coarse, anatomy-based splits, and I will redesign the masks from what they show. I am not probing individual cells.

**Predicted AUROC for this pass:** about 0.88.

```python
# readout_v4.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid: rows 1-2 only. Rows 0 and 3 hold neck/shoulders/abdomen and the
    # black letterbox bars (a hospital artefact), so they get zero weight. Heart cell (row 2, col 2) reduced.
    lung = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.8, 1.0, 1.0, 0.8],
        [0.9, 1.0, 0.7, 0.9],
        [0.0, 0.0, 0.0, 0.0],
    ])

    # column profiles
    flat     = np.array([1.0, 1.0, 1.0, 1.0])   # no column preference
    left     = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right    = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    central  = np.array([0.5, 1.5, 1.5, 0.5])   # vertical lines: mediastinal/heart borders, medial lung
    sobx     = np.array([1.3, 0.6, 1.3, 0.3])   # right chest-wall->lung (col 0), heart->left lung (col 2)
    cen_only = np.array([0.0, 1.0, 1.0, 0.0])   # v4 region test: central columns only
    lat_only = np.array([1.0, 0.0, 0.0, 1.0])   # v4 region test: lateral columns only

    # row selectors
    both  = np.array([0.0, 1.0, 1.0, 0.0])      # both lung rows
    upper = np.array([0.0, 1.0, 0.0, 0.0])      # v4 region test: upper lung row only
    lower = np.array([0.0, 0.0, 1.0, 0.0])      # v4 region test: lower lung row only

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile, rows)
    design = {
        0:  (0.500,  0.0, flat,     both),   # brightness: off
        1:  (0.020, -1.0, sobx,     both),   # Sobel x: sharp chest-wall and heart borders -> normal
        2:  (0.030, -2.0, flat,     both),   # Sobel y: crisp lower rib edges -> normal (anchor, whole lung mask)
        3:  (0.008, -0.5, flat,     both),   # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, central,  both),   # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left,     both),   # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat,     both),   # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right,    both),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, central,  both),   # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left,     upper),  # Gabor 4 px, "/" lines  -> UPPER lung row only (test)
        10: (0.012, -1.0, cen_only, both),   # Gabor 4 px, horizontal -> CENTRAL columns only (test)
        11: (0.008, -0.5, right,    upper),  # Gabor 4 px, "\" lines  -> UPPER lung row only (test)
        12: (0.010, -0.3, central,  both),   # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left,     lower),  # Gabor 6 px, "/" stripes -> LOWER lung row only (test)
        14: (0.014, -1.2, lat_only, both),   # Gabor 6 px, horizontal -> LATERAL columns only (test)
        15: (0.010, -0.6, right,    lower),  # Gabor 6 px, "\" stripes -> LOWER lung row only (test)
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof, rowsel = design[f]
        mask = lung * rowsel[:, None] * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the summed edge contributions of the two
    # classes seen in pass 3 (about -11.5 normal, -8.3 pneumonia), slightly on the pneumonia side.
    bias = 10.2
    return weights, float(bias)
```

## USER

PRACTICE PASS 4/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8951 | accuracy 0.8164 | sensitivity 0.8220 | specificity 0.8000
mean P(pneumonia): pneumonia images 0.7600, normal images 0.2657
practice_image_id,label,p_pneumonia
P03783,1,0.2518
P01107,0,0.0952
P04604,1,0.7519
P05699,1,0.4370
P02496,1,0.1079
P05502,1,0.9577
P00678,0,0.0796
P03021,1,0.9286
P05357,1,0.4545
P05746,1,0.9895
P01914,0,0.2435
P04908,1,0.8331
P04433,1,0.9790
P05168,1,0.9790
P03118,1,0.3941
P03891,1,0.8587
P02974,1,0.2740
P00698,0,0.7166
P01548,0,0.8008
P03352,1,0.9395
P05696,1,0.6433
P02353,1,0.1158
P01763,0,0.0683
P02163,1,0.9379
P00775,0,0.1713
P02179,1,0.7173
P05811,0,0.6086
P04437,1,0.5943
P01654,0,0.1515
P02053,1,0.9151
P03514,1,0.8614
P03434,1,0.9900
P01287,0,0.2323
P03126,1,0.6515
P01915,0,0.2118
P05775,1,0.4715
P05570,1,0.8631
P05057,1,0.7605
P00760,0,0.0563
P04940,1,0.8297
P04256,1,0.7208
P04906,1,0.9322
P03664,1,0.6327
P04954,1,0.7436
P04078,1,0.9409
P05269,1,0.8715
P00952,0,0.1244
P05809,0,0.5584
P04939,1,0.9255
P04495,1,0.9658
P05821,1,0.9810
P01172,0,0.0508
P03015,1,0.9559
P00821,0,0.0207
P01401,0,0.0572
P03024,1,0.9205
P05105,1,0.7801
P01118,0,0.3677
P03846,1,0.9250
P00665,0,0.0218
P05240,1,0.9949
P02183,1,0.9911
P03027,1,0.9475
P01570,0,0.5875
P02533,1,0.0939
P04609,1,0.9428
P04970,1,0.9344
P03860,1,0.1803
P04499,1,0.9869
P03304,1,0.9437
P02531,1,0.0556
P04468,1,0.9293
P02397,1,0.5912
P01128,0,0.3386
P00628,0,0.0344
P02682,1,0.6303
P03858,1,0.7982
P03894,1,0.9312
P05130,1,0.8609
P02273,1,0.9241
P03242,1,0.7076
P04835,1,0.9523
P04814,1,0.9021
P04432,1,0.6886
P03028,1,0.9800
P05226,1,0.7521
P05127,1,0.9245
P04079,1,0.9811
P04955,1,0.1104
P02180,1,0.7189
P04501,1,0.9781
P02504,1,0.6616
P02300,1,0.8103
P04836,1,0.0271
P02743,1,0.8302
P03244,1,0.6127
P04126,1,0.9097
P04443,1,0.7634
P05516,1,0.7055
P03025,1,0.9476
P01360,0,0.0261
P03317,1,0.8057
P02339,1,0.8535
P02973,1,0.9847
P04947,1,0.5306
P00729,0,0.1305
P01931,0,0.0817
P03355,1,0.9137
P04447,1,0.9734
P02554,1,0.9891
P04451,1,0.4269
P03036,1,0.7580
P00862,0,0.2168
P02408,1,0.3452
P05672,1,0.9217
P05738,1,0.9642
P05369,1,0.9891
P03319,1,0.5618
P00816,0,0.1021
P01533,0,0.2806
P01735,0,0.1955
P03639,1,0.9095
P05586,1,0.9896
P00679,0,0.3743
P04490,1,0.9496
P01047,0,0.5693
P02052,1,0.3733
P03026,1,0.7530
P02191,1,0.9948
P05208,1,0.9908
P02797,1,0.7639
P03782,1,0.7229
P00638,0,0.0919
P05808,0,0.9184
P04904,1,0.9497
P02152,1,0.9900
P01972,1,0.9752
P03839,1,0.9547
P03632,1,0.9912
P04483,1,0.9427
P02362,1,0.8762
P02368,1,0.9118
P05807,1,0.9659
P03072,1,0.2081
P03181,1,0.2467
P02272,1,0.9816
P05358,1,0.8390
P01963,1,0.9121
P02207,1,0.5368
P04467,1,0.9146
P02911,1,0.9560
P01109,0,0.3064
P00861,0,0.1169
P03354,1,0.8962
P02033,1,0.6335
P01381,0,0.0047
P00802,0,0.0149
P03294,1,0.9548
P00858,0,0.2283
P04936,1,0.9762
P02777,1,0.7617
P02555,1,0.9895
P02185,1,0.9603
P02080,1,0.8392
P01678,0,0.5435
P01119,0,0.2243
P01032,0,0.1783
P04867,1,0.9434
P00866,0,0.2935
P03929,1,0.1397
P04602,1,0.7608
P03392,1,0.9569
P04128,1,0.4105
P04438,1,0.9360
P05806,1,0.8750
P03269,1,0.7758
P05654,1,0.7747
P05161,1,0.7352
P01388,0,0.0058
P00687,0,0.3736
P01658,0,0.0711
P04907,1,0.9724
P02383,1,0.8432
P02630,1,0.6036
P02752,1,0.9271
P03017,1,0.9375
P01252,0,0.2661
P04309,1,0.7720
P04909,1,0.9673
P01801,0,0.3143
P05408,1,0.9820
P05318,1,0.2594
P03263,1,0.6988
P04260,1,0.8883
P02912,1,0.9906
P04638,1,0.4180
P04158,1,0.9759
P00728,0,0.2341
P04989,1,0.9583
P04449,1,0.3224
P04258,1,0.1475
P03014,1,0.9510
P02681,1,0.9297
P05422,1,0.3606
P02359,1,0.9333
P01707,0,0.5574
P01856,0,0.0036
P05773,1,0.9951
P01978,1,0.9936
P00855,0,0.5845
P04621,1,0.8983
P01023,0,0.0650
P01126,0,0.6036
P03013,1,0.9719
P03533,1,0.9493
P04969,1,0.6304
P01513,0,0.4449
P01950,0,0.9402
P05442,1,0.2734
P05026,1,0.9463
P01444,0,0.3265
P02184,1,0.9509
P03182,1,0.8956
P05375,1,0.9562
P01543,0,0.6183
P02503,1,0.1390
P00746,0,0.1304
P04905,1,0.9292
P04496,1,0.1253
P00797,0,0.0141
P04068,1,0.9712
P01662,0,0.1246
P02776,1,0.2577
P01122,0,0.4972
P03122,1,0.5239
P02392,1,0.0741
P05745,1,0.4925
P01314,0,0.0067
P02270,1,0.8980
P03349,1,0.7468
P01274,0,0.2364
P03034,1,0.9951
P02454,1,0.0330
P01235,0,0.2985
P05460,1,0.5427
P05121,1,0.9946
P04431,1,0.0624
P05569,1,0.8910
P02954,1,0.9512
P03116,1,0.9828
P05794,1,0.7767
P02396,1,0.8513
P02034,1,0.9596
P02763,1,0.8296
P01686,0,0.0588
P04081,1,0.4142
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42687,0.33755,0.195,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02967,0.01875,0.069,0.000,-1.8534,-1.3098
2,Sobel y (horizontal edges),0.03735,0.02590,0.063,0.000,-2.5854,-1.7707
3,Laplacian,0.01428,0.00979,0.083,0.000,-1.0566,-0.7783
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00289,0.00219,0.184,0.000,-0.1667,-0.1301
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00367,0.00235,0.081,0.000,-0.2561,-0.1818
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00418,0.00305,0.106,0.000,-0.2588,-0.1831
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00376,0.00244,0.082,0.000,-0.2605,-0.1852
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00856,0.00614,0.142,0.000,-0.3838,-0.2811
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00810,0.00549,0.077,0.000,-0.5751,-0.4467
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01220,0.00863,0.074,0.000,-1.1852,-0.7727
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00817,0.00560,0.083,0.000,-0.5844,-0.4577
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00897,0.00646,0.126,0.000,-0.3055,-0.2226
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00727,0.083,0.000,-0.7495,-0.5312
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01171,0.00833,0.073,0.000,-0.7617,-0.6417
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01044,0.00737,0.086,0.000,-0.7350,-0.5257

## FABLE52 (turn 4)

**PRACTICE PASS 5**

## What the pass 4 report told me

- **AUROC rose from 0.872 to 0.895 on nearly the same images** (242 of the 256 were also in pass 1). The gain comes from removing brightness together with the version 3 column changes; I cannot separate the two exactly, but the column changes moved only a small share of the logit. Brightness stays off.
- **Central columns carry far more signal than lateral ones.** The pneumonia-to-normal contribution ratio (lower is better) fell to 0.65 for the central-only filter and rose to 0.84 for the lateral-only one.
- **The lower lung row is somewhat better than the upper.** Row 2 gave ratios of about 0.71 and row 1 about 0.78.

| Test | Filter | Region | Ratio in pass 4 | Pass 1 baseline (whole lung mask) |
|---|---|---|---|---|
| Columns | 10 | Central (columns 1–2) | 0.65 | 0.70 |
| Columns | 14 | Lateral (columns 0 and 3) | 0.84 | 0.72 |
| Rows | 9, 11 | Upper (row 1) | 0.78, 0.78 | 0.73, 0.73 |
| Rows | 13, 15 | Lower (row 2) | 0.71, 0.72 | 0.75, 0.75 |

This fits the anatomy. Columns 0 and 3 contain arms, skin edges, markers and whatever the framing lets in, none of which fades with pneumonia. Columns 1–2 are always chest, and childhood pneumonia is mostly perihilar and lower-zone. The two filters aimed only at row 2 gave no sign that the heart cell is a bad place to look.

## Changes in this pass

1. **New lung mask for all edge filters.** It is concentrated on the central columns, with the lower row somewhat heavier. The lateral cells keep a small weight because they still carry some signal (ratio 0.84) and help average out noise. The vertical Gabors now use this mask directly; it is nearly the same as their version 3 placement.

   ```
   row 1:  0.3   1.0   1.0   0.3
   row 2:  0.4   1.25  1.1   0.4
   ```

2. **Sobel x moved onto the heart border.** This kernel fires only where the image goes from bright on the left to dark on the right. Anatomically that is the heart and mediastinum against the left lung, in column 2. Its column profile changes from `[1.3, 0.6, 1.3, 0.3]` to `[1.0, 0.6, 1.4, 0.5]` on top of the new mask, so column 0 (chest wall to right lung, but also arm to background) loses most of its weight. I expect its ratio to fall below the current 0.71; if it rises, I will restore column 0.

3. **Bias set to 10.8.** From the pass 4 region values I estimate the summed contributions under the new mask at about −12.6 for normals and −8.6 for pneumonia. This set ran about 0.1–0.2 more negative than the pass 1 set in pass 2. The bias sits just on the pneumonia side of the midpoint, as in pass 4, where sensitivity and specificity came out balanced.

Filter strengths, the diagonal left and right profiles, and the zero weight on rows 0 and 3 are unchanged.

**How I will judge it.** This pass runs on nearly the same images as pass 2, where version 2 scored 0.881. I will also check that each filter's ratio drops towards 0.65–0.70.

**Predicted AUROC for this pass:** about 0.90.

```python
# readout_v5.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars,
    # a hospital artefact) get zero weight. v5: concentrated on the central columns (always chest;
    # perihilar and medial lung) with the lower lung row somewhat heavier; lateral columns
    # (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # v5: Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             #     border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (did not separate the classes in lung cells)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the estimated summed edge contributions of the
    # two classes under the new mask (about -12.6 normal, -8.6 pneumonia), slightly on the pneumonia side.
    bias = 10.8
    return weights, float(bias)
```

## USER

PRACTICE PASS 5/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8985 | accuracy 0.8398 | sensitivity 0.8454 | specificity 0.8226
mean P(pneumonia): pneumonia images 0.8116, normal images 0.2814
practice_image_id,label,p_pneumonia
P01862,0,0.1240
P02953,1,0.9940
P05374,1,0.9932
P00791,0,0.1523
P04440,1,0.0450
P03413,1,0.9023
P05818,1,0.9861
P03083,1,0.6843
P04067,1,0.9720
P04990,1,0.9762
P01635,0,0.1526
P03634,1,0.9944
P03198,1,0.9575
P03303,1,0.9563
P02896,1,0.9474
P01036,0,0.3315
P02571,1,0.0918
P03637,1,0.9548
P01677,0,0.0114
P03859,1,0.5010
P02569,1,0.9037
P04159,1,0.9794
P02584,1,0.9796
P04290,1,0.9953
P03270,1,0.9533
P02873,1,0.8588
P04072,1,0.9725
P02132,1,0.5496
P05469,1,0.1148
P05028,1,0.9922
P03893,1,0.3771
P05587,1,0.6379
P04607,1,0.7546
P05241,1,0.9863
P00701,0,0.4686
P02267,1,0.9019
P02583,1,0.6854
P00661,0,0.0583
P02888,1,0.5343
P02987,1,0.9809
P01294,0,0.6071
P05793,1,0.9938
P03336,1,0.9722
P05239,1,0.9835
P01211,0,0.0282
P03730,1,0.9771
P03322,1,0.9109
P04339,1,0.9879
P02073,1,0.9612
P04452,1,0.9902
P02679,1,0.9542
P01984,1,0.3757
P03271,1,0.1620
P01883,0,0.2981
P04120,1,0.8143
P05126,1,0.9843
P01922,0,0.2663
P04088,1,0.2032
P01474,0,0.1361
P02169,1,0.9680
P01736,0,0.0536
P01783,0,0.4862
P05717,1,0.9896
P04637,1,0.9918
P01997,1,0.0464
P05106,1,0.9193
P01250,0,0.0923
P05125,1,0.9829
P02952,1,0.9858
P03665,1,0.9748
P01206,0,0.0809
P03725,1,0.9887
P01794,0,0.2452
P00620,0,0.5272
P00856,0,0.4025
P01728,0,0.0521
P04868,1,0.9378
P05517,1,0.2770
P01304,0,0.1089
P01479,0,0.1046
P04778,1,0.9821
P02081,1,0.9931
P03845,1,0.9896
P01279,0,0.0579
P04338,1,0.9738
P01313,0,0.5745
P02038,1,0.9198
P04105,1,0.9930
P03320,1,0.9883
P02268,1,0.9927
P04073,1,0.9810
P03438,1,0.9894
P01404,0,0.6171
P03840,1,0.9941
P05616,1,0.6752
P03372,1,0.9400
P05805,1,0.9832
P02095,1,0.9921
P00753,0,0.0508
P04066,1,0.0919
P03857,1,0.9902
P04341,1,0.4602
P03223,1,0.4740
P00639,0,0.2199
P01483,0,0.3915
P02784,1,0.9815
P04082,1,0.4632
P01821,0,0.1574
P04505,1,0.6563
P02556,1,0.0703
P05029,1,0.9979
P04834,1,0.9568
P04816,1,0.7240
P05304,1,0.9940
P02100,1,0.9969
P04952,1,0.9370
P02842,1,0.7234
P05494,1,0.9659
P02874,1,0.9713
P05737,1,0.9810
P04606,1,0.9469
P04257,1,0.9306
P05634,1,0.9908
P01028,0,0.2080
P04209,1,0.9186
P04815,1,0.9509
P03022,1,0.9841
P03295,1,0.9886
P04497,1,0.9940
P01342,0,0.1474
P03849,1,0.8002
P05209,1,0.9808
P00745,0,0.1558
P01035,0,0.5624
P02561,1,0.7122
P01422,0,0.3283
P02364,1,0.0838
P04938,1,0.9730
P05242,1,0.9878
P03316,1,0.9704
P05548,1,0.8635
P02913,1,0.9782
P03121,1,0.9108
P05030,1,0.9935
P01502,0,0.6291
P01300,0,0.2458
P00663,0,0.4106
P02916,1,0.9868
P05412,1,0.9963
P02645,1,0.9854
P04991,1,0.9468
P04311,1,0.1515
P01819,0,0.0696
P04259,1,0.8603
P02988,1,0.0294
P03856,1,0.9395
P01611,0,0.3070
P00946,0,0.2185
P00770,0,0.1602
P05612,1,0.9709
P05243,1,0.9953
P01258,0,0.2494
P04127,1,0.9739
P04968,1,0.9869
P05585,1,0.0101
P02181,1,0.9055
P05160,1,0.2536
P00954,0,0.6048
P03245,1,0.5272
P01013,0,0.4887
P04125,1,0.9412
P02369,1,0.7330
P03638,1,0.9814
P02384,1,0.1385
P05518,1,0.9898
P03848,1,0.0467
P02026,1,0.9152
P03196,1,0.8444
P04070,1,0.9651
P03779,1,0.1813
P01690,0,0.0143
P00803,0,0.0702
P04064,1,0.8517
P05128,1,0.9607
P04951,1,0.9011
P02570,1,0.3770
P04157,1,0.9971
P04279,1,0.9744
P05059,1,0.4609
P01681,0,0.2623
P01403,0,0.3588
P01615,0,0.1642
P02898,1,0.9377
P01010,0,0.9085
P04953,1,0.9471
P02619,1,0.8581
P05554,1,0.9819
P04779,1,0.7234
P02917,1,0.1069
P03669,1,0.9977
P03636,1,0.9950
P02680,1,0.9806
P03371,1,0.8659
P04069,1,0.9787
P03728,1,0.9734
P01660,0,0.1646
P00863,0,0.2983
P04435,1,0.9636
P05245,1,0.8867
P04210,1,0.6504
P03023,1,0.9613
P03847,1,0.9550
P05583,1,0.5405
P02074,1,0.9465
P04207,1,0.9492
P02644,1,0.9898
P01117,0,0.4675
P02512,1,0.9863
P04448,1,0.9757
P02965,1,0.2124
P04233,1,0.8282
P00648,0,0.6258
P05819,1,0.8263
P03453,1,0.9501
P03726,1,0.9524
P04608,1,0.2471
P04280,1,0.9545
P05210,1,0.6376
P00654,0,0.5156
P01522,0,0.1017
P04445,1,0.9961
P03663,1,0.9974
P01490,0,0.3753
P05207,1,0.1601
P03114,1,0.8199
P05251,1,0.9902
P00747,0,0.2364
P05356,1,0.9879
P03729,1,0.2312
P02494,1,0.9986
P02532,1,0.9793
P03781,1,0.9816
P02407,1,0.9981
P03370,1,0.8658
P05635,1,0.9299
P02509,1,0.1147
P03350,1,0.9966
P02076,1,0.9514
P05810,0,0.8400
P02778,1,0.8667
P03458,1,0.9853
P03068,1,0.9015
P01396,0,0.0375
P01145,0,0.0979
P05774,1,0.9351
P00695,0,0.2643
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42187,0.33491,0.211,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02983,0.01911,0.073,0.000,-1.8873,-1.2396
2,Sobel y (horizontal edges),0.03779,0.02622,0.076,0.000,-2.7109,-1.8271
3,Laplacian,0.01430,0.00981,0.081,0.000,-1.0501,-0.7316
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00219,0.185,0.000,-0.1696,-0.1289
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00364,0.00235,0.081,0.000,-0.2462,-0.1660
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00426,0.00312,0.093,0.000,-0.2989,-0.2051
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00378,0.00244,0.083,0.000,-0.2481,-0.1678
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00863,0.00618,0.138,0.000,-0.3904,-0.2813
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00806,0.00553,0.088,0.000,-0.6048,-0.4159
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01223,0.00874,0.079,0.000,-1.0657,-0.7282
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00824,0.00565,0.088,0.000,-0.6031,-0.4149
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00904,0.00652,0.122,0.000,-0.3100,-0.2235
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01034,0.00733,0.091,0.000,-0.7063,-0.4963
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00842,0.079,0.000,-1.0403,-0.7231
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01052,0.00743,0.090,0.000,-0.7032,-0.4932

## FABLE52 (turn 5)

**PRACTICE PASS 6**

## What the pass 5 report told me

- **The new mask helped on paired images.** Pass 5 ran on nearly the same images as pass 2 (242 of 256 shared) and AUROC rose from 0.881 to 0.8985. Passes 2 and 5 also differ by the version 3 column changes, so this is the combined effect of versions 3 and 5.
- **Every filter moved the way I predicted.** The pneumonia-to-normal contribution ratio (lower is better) fell for all of them compared with pass 2.

| Filters | Ratio in pass 2 | Ratio in pass 5 |
|---|---|---|
| 1 Sobel x | 0.72 | 0.66 |
| 2 Sobel y | 0.71 | 0.67 |
| 3 Laplacian | 0.74 | 0.70 |
| 10, 14 horizontal Gabors | 0.72, 0.75 | 0.68, 0.70 |
| 9, 11, 13, 15 diagonal Gabors | 0.74–0.76 | 0.69–0.70 |
| 4, 8, 12 vertical Gabors | 0.85–0.90 | 0.72–0.76 |

- **Sobel x on the heart border is now my best single filter**, so that change stays.
- **My bias estimate was slightly off but landed well.** I predicted summed contributions of about −12.6 and −8.6; they were −12.0 on normals and −8.2 on pneumonia. With bias 10.8, sensitivity was 0.85 and specificity 0.82, so I leave it.

## Why this pass is the same readout again

This file is version 5 with no changes.

The mask ratios have converged at about 0.66–0.70, so further mask tuning will gain little. The ideas I have left cannot be judged from the filter report, because their effect is on spread within each class and not on class means. They can only be judged by AUROC on the same images with and without the change.

At the moment I have a version 5 score for only one of the three image sets (0.8985, pass 5). This pass gives the version 5 baseline on the third set, where version 3 scored 0.871. It also checks that the mask gain was not specific to one set.

## What I plan to test against the baselines, one change at a time

1. **Vertical-line Gabors as "lung markings relative to rib contrast".** Filters 4, 8 and 12 fade least in pneumonia. That may be because perihilar streaky markings add vertical texture while haze removes rib contrast. A small positive weight in the central cells would test this.
2. **Brightness as an exposure normaliser.** A modest positive weight in the central cells would test whether it cancels image-to-image gain differences in the edge filters.
3. **More weight on the lower lung row.**

Rows 0 and 3 stay at zero weight throughout, because of the letterbox bars.

**Predicted AUROC for this pass:** about 0.89.

```python
# readout_v5.py  (resubmitted unchanged as the paired baseline for practice pass 6)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars,
    # a hospital artefact) get zero weight. Concentrated on the central columns (always chest;
    # perihilar and medial lung) with the lower lung row somewhat heavier; lateral columns
    # (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (did not separate the classes in lung cells)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the summed edge contributions of the two
    # classes (about -12.0 normal, -8.2 pneumonia in pass 5), slightly on the pneumonia side.
    bias = 10.8
    return weights, float(bias)
```

## USER

PRACTICE PASS 6/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8981 | accuracy 0.8359 | sensitivity 0.8804 | specificity 0.7222
mean P(pneumonia): pneumonia images 0.8452, normal images 0.3437
practice_image_id,label,p_pneumonia
P04080,1,0.8617
P03662,1,0.9734
P05718,1,0.9486
P05642,1,0.9518
P01675,0,0.0817
P05740,1,0.5845
P02182,1,0.8124
P03115,1,0.1584
P04160,1,0.9355
P04387,1,0.9581
P03495,1,0.9485
P04430,1,0.9888
P04489,1,0.9854
P01928,0,0.1371
P01903,0,0.0013
P01685,0,0.2093
P01303,0,0.2441
P00718,0,0.5389
P04427,1,0.9421
P02816,1,0.8958
P03855,1,0.6200
P04071,1,0.9585
P05166,1,0.9609
P03272,1,0.9623
P04488,1,0.9929
P01236,0,0.4414
P03393,1,0.9626
P01170,0,0.0664
P05056,1,0.9916
P05224,1,0.9855
P03318,1,0.9901
P04446,1,0.9842
P04444,1,0.9738
P05380,1,0.9938
P02781,1,0.9964
P03016,1,0.9722
P01059,0,0.0668
P04123,1,0.1886
P04091,1,0.9749
P02914,1,0.9171
P02079,1,0.7901
P05525,1,0.9092
P01550,0,0.4648
P02550,1,0.9443
P00768,0,0.0134
P01373,0,0.5040
P04090,1,0.9935
P04910,1,0.8877
P05725,1,0.9010
P01769,0,0.0346
P01692,0,0.0336
P02955,1,0.9727
P03086,1,0.9867
P04502,1,0.9950
P05167,1,0.3392
P05107,1,0.9250
P05804,1,0.9390
P01867,0,0.2938
P01498,0,0.1924
P03631,1,0.9916
P05032,1,0.7194
P02358,1,0.9694
P05225,1,0.9838
P02551,1,0.9156
P05580,1,0.9955
P05058,1,0.9924
P02164,1,0.1568
P00789,0,0.0386
P01198,0,0.7900
P00854,0,0.7653
P02915,1,0.9917
P01021,0,0.2180
P05641,1,0.9838
P01962,1,0.9927
P03373,1,0.9915
P04491,1,0.7440
P03222,1,0.9640
P02558,1,0.8090
P01111,0,0.7953
P03199,1,0.9387
P04340,1,0.9666
P04482,1,0.9705
P04310,1,0.9704
P05120,1,0.9954
P05027,1,0.9943
P05653,1,0.5681
P02068,1,0.8533
P04292,1,0.9861
P04988,1,0.9918
P03351,1,0.9892
P01508,0,0.9121
P02037,1,0.9958
P05252,1,0.9977
P05031,1,0.3627
P05159,1,0.8679
P05421,1,0.9784
P02178,1,0.9382
P01046,0,0.5366
P00749,0,0.1089
P03117,1,0.7860
P02067,1,0.9895
P01461,0,0.5965
P02972,1,0.9960
P01334,0,0.3829
P01689,0,0.3085
P01998,1,0.9439
P03454,1,0.8958
P04426,1,0.1313
P02476,1,0.9713
P05060,1,0.9160
P04500,1,0.9815
P04869,1,0.8698
P04208,1,0.0680
P02548,1,0.3684
P03780,1,0.7815
P02796,1,0.7809
P01399,0,0.2359
P04089,1,0.9747
P02131,1,0.2210
P04504,1,0.9358
P03542,1,0.9871
P01382,0,0.5779
P03727,1,0.9649
P00751,0,0.2603
P01326,0,0.1923
P01566,0,0.2689
P01603,0,0.0263
P04232,1,0.9915
P04837,1,0.9938
P03670,1,0.9922
P04603,1,0.9597
P01512,0,0.2471
P02365,1,0.3552
P02782,1,0.8140
P05270,1,0.9788
P02271,1,0.9973
P03635,1,0.9869
P03305,1,0.9782
P04623,1,0.8411
P00734,0,0.4698
P02798,1,0.9859
P02557,1,0.0739
P02398,1,0.2909
P02101,1,0.9650
P01238,0,0.0278
P04124,1,0.9885
P04946,1,0.1861
P02508,1,0.9994
P02540,1,0.9982
P04498,1,0.9724
P05537,1,0.9952
P03534,1,0.9878
P01817,0,0.0758
P03048,1,0.9326
P05823,1,0.8327
P05739,1,0.9972
P02477,1,0.2866
P05555,1,0.5614
P01804,0,0.4673
P00776,0,0.4034
P01141,0,0.1637
P02631,1,0.7550
P00684,0,0.0031
P00853,0,0.7312
P01176,0,0.0140
P00798,0,0.4699
P01005,0,0.7781
P00840,0,0.2372
P03315,1,0.9975
P04436,1,0.9848
P02027,1,0.9229
P01564,0,0.5809
P04503,1,0.9979
P01402,0,0.1858
P04450,1,0.9844
P01254,0,0.4400
P03087,1,0.9860
P01467,0,0.9921
P00748,0,0.0564
P05165,1,0.1185
P04429,1,0.9842
P03047,1,0.9746
P04119,1,0.9193
P03120,1,0.8832
P01971,1,0.9908
P03035,1,0.4115
P04428,1,0.9808
P04639,1,0.7040
P03129,1,0.9531
P02553,1,0.8877
P02360,1,0.8935
P04622,1,0.1768
P01941,0,0.9752
P01243,0,0.2664
P05673,1,0.9831
P05584,1,0.9503
P01698,0,0.2607
P04487,1,0.9755
P02620,1,0.6213
P04434,1,0.9842
P03069,1,0.5456
P02124,1,0.9938
P05055,1,0.9838
P01542,0,0.1130
P01800,0,0.2200
P01471,0,0.2029
P05615,1,0.9905
P00857,0,0.3981
P02783,1,0.9190
P01973,1,0.9307
P01171,0,0.0689
P04937,1,0.9893
P04439,1,0.9182
P04777,1,0.9941
P03243,1,0.6442
P01218,0,0.0850
P01150,0,0.0136
P03374,1,0.9859
P01390,0,0.6039
P02552,1,0.9833
P00977,0,0.6711
P02779,1,0.4329
P02361,1,0.0769
P05590,1,0.9924
P03516,1,0.9950
P00852,0,0.2672
P04833,1,0.9716
P03180,1,0.9657
P02897,1,0.6961
P02455,1,0.4617
P03892,1,0.9120
P04388,1,0.9937
P00874,0,0.3967
P05558,1,0.9344
P01454,0,0.8909
P00761,0,0.7329
P01805,0,0.4539
P03668,1,0.5291
P04104,1,0.9187
P05129,1,0.9704
P01586,0,0.0135
P02208,1,0.0709
P05407,1,0.9656
P04336,1,0.9649
P04337,1,0.9756
P04950,1,0.9277
P05244,1,0.9982
P02391,1,0.9958
P02549,1,0.1371
P03353,1,0.9869
P01558,0,0.5084
P05054,1,0.9920
P01773,0,0.5821
P01257,0,0.3388
P03633,1,0.9375
P03383,1,0.7848
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41815,0.33335,0.200,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02948,0.01855,0.083,0.000,-1.8568,-1.2091
2,Sobel y (horizontal edges),0.03631,0.02586,0.088,0.000,-2.6430,-1.7398
3,Laplacian,0.01404,0.00963,0.091,0.000,-1.0414,-0.7070
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00287,0.00215,0.195,0.000,-0.1700,-0.1249
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00357,0.00230,0.094,0.000,-0.2452,-0.1614
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00412,0.00307,0.104,0.000,-0.2939,-0.1987
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00371,0.00239,0.097,0.000,-0.2464,-0.1627
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00850,0.00596,0.150,0.000,-0.3869,-0.2707
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00792,0.00540,0.088,0.000,-0.5969,-0.4015
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01212,0.00860,0.072,0.000,-1.0399,-0.7018
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00814,0.00550,0.092,0.000,-0.5955,-0.3997
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00892,0.00630,0.131,0.000,-0.3062,-0.2147
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01020,0.00715,0.089,0.000,-0.6955,-0.4777
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01162,0.00828,0.074,0.000,-1.0158,-0.6954
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01041,0.00724,0.091,0.000,-0.6924,-0.4738

## FABLE52 (turn 6)

**PRACTICE PASS 7**

## What the pass 6 report told me

- **The version 5 mask gain is confirmed on a second image set.** Pass 6 ran on nearly the same images as pass 3 (242 of 256 shared), and AUROC rose from 0.871 (version 3) to 0.898 (version 5). The only difference between those versions is the central-column mask and the Sobel x move to the heart border.
- **Every filter's contribution ratio fell again, as designed.** The pneumonia-to-normal ratio (lower is better) dropped for all filters compared with pass 3.

| Filters | Ratio in pass 3 | Ratio in pass 6 |
|---|---|---|
| 1 Sobel x | 0.70 | 0.65 |
| 2 Sobel y | 0.70 | 0.66 |
| 3 Laplacian | 0.73 | 0.68 |
| 10, 14 horizontal Gabors | 0.71, 0.73 | 0.67, 0.68 |
| 9, 11, 13, 15 diagonal Gabors | 0.73–0.76 | 0.67–0.69 |
| 4, 8, 12 vertical Gabors | 0.71–0.75 | 0.70–0.73 |

- **The threshold leans too far towards pneumonia.** The summed contributions were about −11.8 on normals and −7.9 on pneumonia, with a midpoint near −9.9. In pass 5 they were −12.0 and −8.2, with a midpoint near −10.1. A bias of 10.8 sits 0.7–0.9 above those midpoints, which gave specificity 0.72 against sensitivity 0.88 here.

## This pass: same weights, one bias change

1. **Weights are unchanged from version 5.** This gives the version 5 baseline on the first image set, the only one that lacks it. The other two baselines are 0.8985 (pass 5) and 0.8981 (pass 6). After this, every later pass can be compared with version 5 on about 242 shared images.
2. **Bias lowered from 10.8 to 10.5.** This is still slightly on the pneumonia side of the midpoints (about 10.0), because pneumonia is the more common class. It should trade a little sensitivity for a clearly better specificity. The bias shifts every logit equally, so it cannot change AUROC, and the baseline stays clean.

## Plan after this pass

The remaining ideas act on spread within each class, so they need paired AUROC comparisons. I will test each one separately against version 5, one per image set:

- **Pass 8:** brightness in the central lung cells with a positive weight, as an exposure normaliser.
- **Pass 9:** vertical-line Gabors (4, 8, 12) removed or given a small positive weight, since they fade least in pneumonia.
- **Pass 10:** a third single change, chosen after seeing those two results.
- **Passes 11–13:** the changes that helped, combined and confirmed on all three sets.

Rows 0 and 3 stay at zero weight throughout.

**Predicted AUROC for this pass:** about 0.905. Version 4, which had only part of this mask, scored 0.895 on these images. I expect sensitivity and specificity both near 0.82–0.85.

```python
# readout_v5b.py  (version 5 weights, bias 10.5; baseline on the first practice set)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars,
    # a hospital artefact) get zero weight. Concentrated on the central columns (always chest;
    # perihilar and medial lung) with the lower lung row somewhat heavier; lateral columns
    # (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (did not separate the classes in lung cells)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the summed edge contributions of the two
    # classes (about -12 normal, -8 pneumonia; midpoint about -10), slightly on the pneumonia side.
    bias = 10.5
    return weights, float(bias)
```

## USER

PRACTICE PASS 7/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9167 | accuracy 0.8320 | sensitivity 0.8571 | specificity 0.7612
mean P(pneumonia): pneumonia images 0.8154, normal images 0.2877
practice_image_id,label,p_pneumonia
P05368,1,0.6952
P01379,0,0.4079
P01110,0,0.1799
P04289,1,0.2688
P05155,1,0.9749
P05776,1,0.5079
P01743,0,0.5766
P01190,0,0.4826
P04389,1,0.9706
P03861,1,0.7240
P05338,1,0.7841
P02740,1,0.8533
P03241,1,0.9356
P04605,1,0.2502
P03783,1,0.3181
P01107,0,0.1732
P04604,1,0.9056
P05699,1,0.3584
P02496,1,0.1723
P05502,1,0.9936
P00678,0,0.0462
P03021,1,0.9678
P05357,1,0.5691
P05746,1,0.9955
P01914,0,0.2329
P04908,1,0.9329
P04433,1,0.9925
P05168,1,0.9819
P03118,1,0.5497
P03891,1,0.9478
P02974,1,0.3232
P00698,0,0.6266
P01548,0,0.7141
P03352,1,0.9733
P05696,1,0.6557
P02353,1,0.0931
P01763,0,0.0762
P02163,1,0.9552
P00775,0,0.1984
P02179,1,0.8713
P05811,0,0.6082
P04437,1,0.8502
P01654,0,0.2321
P02053,1,0.9201
P03514,1,0.9362
P03434,1,0.9945
P01287,0,0.3260
P03126,1,0.6826
P01915,0,0.2449
P05775,1,0.5164
P05570,1,0.8919
P05057,1,0.9154
P00760,0,0.0881
P04940,1,0.8843
P04256,1,0.7740
P04906,1,0.9636
P03664,1,0.9174
P04954,1,0.8403
P04078,1,0.9494
P05269,1,0.9461
P00952,0,0.1212
P05809,0,0.6150
P04939,1,0.9528
P04495,1,0.9819
P05821,1,0.9905
P01172,0,0.0619
P03015,1,0.9875
P00821,0,0.0171
P01401,0,0.1060
P03024,1,0.9612
P05105,1,0.8859
P01118,0,0.1643
P03846,1,0.9722
P00665,0,0.0136
P05240,1,0.9972
P02183,1,0.9965
P03027,1,0.9729
P01570,0,0.5799
P02533,1,0.2308
P04609,1,0.9377
P04970,1,0.9804
P03860,1,0.1865
P04499,1,0.9931
P03304,1,0.9695
P02531,1,0.1827
P04468,1,0.9635
P02397,1,0.8377
P01128,0,0.5437
P00628,0,0.0292
P02682,1,0.8104
P03858,1,0.8313
P03894,1,0.9567
P05130,1,0.8380
P02273,1,0.9673
P03242,1,0.9007
P04835,1,0.9860
P04814,1,0.9258
P04432,1,0.8329
P03028,1,0.9905
P05226,1,0.7888
P05127,1,0.9538
P04079,1,0.9932
P04955,1,0.3790
P02180,1,0.8464
P04501,1,0.9868
P02504,1,0.6788
P02300,1,0.8911
P04836,1,0.0636
P02743,1,0.8435
P03244,1,0.7994
P04126,1,0.9517
P04443,1,0.8656
P05516,1,0.9039
P03025,1,0.9725
P01360,0,0.0434
P03317,1,0.8541
P02339,1,0.9283
P02973,1,0.9827
P04947,1,0.4453
P00729,0,0.2265
P01931,0,0.1639
P03355,1,0.9494
P04447,1,0.9871
P02554,1,0.9973
P04451,1,0.6200
P03036,1,0.8159
P00862,0,0.2654
P02408,1,0.4879
P05672,1,0.9610
P05738,1,0.9887
P05369,1,0.9957
P03319,1,0.6465
P00816,0,0.0819
P01533,0,0.3266
P01735,0,0.1627
P03639,1,0.9576
P05586,1,0.9955
P00679,0,0.2481
P04490,1,0.9760
P01047,0,0.5855
P02052,1,0.5018
P03026,1,0.8944
P02191,1,0.9974
P05208,1,0.9956
P02797,1,0.9350
P03782,1,0.9252
P00638,0,0.0519
P05808,0,0.9119
P04904,1,0.9693
P02152,1,0.9961
P01972,1,0.9944
P03839,1,0.9653
P03632,1,0.9958
P04483,1,0.9533
P02362,1,0.8655
P02368,1,0.9698
P05807,1,0.9812
P03072,1,0.3084
P03181,1,0.3379
P02272,1,0.9922
P05358,1,0.9206
P01963,1,0.9730
P02207,1,0.8600
P04467,1,0.9590
P02911,1,0.9728
P01109,0,0.2102
P00861,0,0.1905
P03354,1,0.9305
P02033,1,0.8083
P01381,0,0.0070
P00802,0,0.0100
P03294,1,0.9674
P00858,0,0.2850
P04936,1,0.9899
P02777,1,0.9254
P02555,1,0.9966
P02185,1,0.9841
P02080,1,0.9074
P01678,0,0.5786
P01119,0,0.3034
P01032,0,0.1624
P04867,1,0.9755
P00866,0,0.2645
P03929,1,0.3731
P04602,1,0.9307
P03392,1,0.9471
P04128,1,0.4262
P04438,1,0.9755
P05806,1,0.9126
P03269,1,0.8970
P05654,1,0.6729
P05161,1,0.8904
P01388,0,0.0206
P00687,0,0.4206
P01658,0,0.1083
P04907,1,0.9905
P02383,1,0.7649
P02630,1,0.5390
P02752,1,0.9353
P03017,1,0.9682
P01252,0,0.3438
P04309,1,0.8696
P04909,1,0.9904
P01801,0,0.4539
P05408,1,0.9932
P05318,1,0.3224
P03263,1,0.7919
P04260,1,0.9534
P02912,1,0.9958
P04638,1,0.4504
P04158,1,0.9795
P00728,0,0.1892
P04989,1,0.9802
P04449,1,0.5201
P04258,1,0.3125
P03014,1,0.9738
P02681,1,0.9765
P05422,1,0.3012
P02359,1,0.9710
P01707,0,0.6159
P01856,0,0.0062
P05773,1,0.9979
P01978,1,0.9978
P00855,0,0.5782
P04621,1,0.9351
P01023,0,0.1559
P01126,0,0.5613
P03013,1,0.9876
P03533,1,0.9657
P04969,1,0.8757
P01513,0,0.3107
P01950,0,0.9661
P05442,1,0.2127
P05026,1,0.9678
P01444,0,0.3728
P02184,1,0.9673
P03182,1,0.9148
P05375,1,0.9759
P01543,0,0.5533
P02503,1,0.1643
P00746,0,0.1440
P04905,1,0.9711
P04496,1,0.2562
P00797,0,0.0266
P04068,1,0.9901
P01662,0,0.1739
P02776,1,0.4956
P01122,0,0.5304
P03122,1,0.5196
P02392,1,0.1264
P05745,1,0.5269
P01314,0,0.0177
P02270,1,0.9680
P03349,1,0.9159
P01274,0,0.1846
P03034,1,0.9983
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42248,0.33375,0.196,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02935,0.01868,0.076,0.000,-1.8419,-1.2253
2,Sobel y (horizontal edges),0.03707,0.02583,0.067,0.000,-2.6673,-1.7538
3,Laplacian,0.01408,0.00977,0.094,0.000,-1.0290,-0.7248
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00284,0.00218,0.196,0.000,-0.1655,-0.1297
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00362,0.00235,0.091,0.000,-0.2445,-0.1656
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00417,0.00303,0.104,0.000,-0.2922,-0.1979
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00370,0.00244,0.093,0.000,-0.2446,-0.1672
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00845,0.00610,0.151,0.000,-0.3802,-0.2796
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00801,0.00547,0.084,0.000,-0.6002,-0.4094
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01212,0.00860,0.077,0.000,-1.0477,-0.7074
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00808,0.00558,0.092,0.000,-0.5903,-0.4092
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00887,0.00643,0.134,0.000,-0.3022,-0.2211
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01026,0.00724,0.089,0.000,-0.6991,-0.4863
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01162,0.00831,0.077,0.000,-1.0225,-0.7031
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01033,0.00734,0.094,0.000,-0.6872,-0.4849

## FABLE52 (turn 7)

**PRACTICE PASS 8**

## What the pass 7 report told me

- **Version 5 now has a baseline on all three image sets.** It scored 0.917 here, 0.8985 in pass 5 and 0.898 in pass 6.
- **The mask gain holds on this set too.** Pass 7 shared 242 images with pass 4, where version 4 scored 0.895. Version 4 had only part of the central mask.
- **Contribution ratios are stable across sets.** The pneumonia-to-normal ratio is about 0.66 for the Sobels, 0.68–0.70 for the horizontal and diagonal Gabors, and 0.73–0.78 for the vertical Gabors.
- **The threshold still leans towards pneumonia.** The summed contributions were −11.8 on normals and −8.1 on pneumonia. Bias 10.5 gave sensitivity 0.86 and specificity 0.76, so for an edge-only readout I would now use about 10.2.

## What this pass tests: brightness in the central lung cells only

Version 1 used brightness over the whole lung mask, where it did not differ between classes, and removing it probably helped. That mask included the lateral columns. Wide pneumonia films show arms and black background there, which pulls their brightness down for framing reasons.

The central cells are always chest. I have two reasons to expect a positive signal there:

1. **Opacity and poor inspiration.** Consolidation, perihilar haze and a higher diaphragm should make the medial lung zones brighter in pneumonia.
2. **Exposure.** A dark, low-gain film has weak edges for technical reasons, and my edge-only readout pushes it towards pneumonia. A positive brightness weight pushes it back.

**The single change:**

- Filter 0 gets +10 per unit of brightness, the same strength as in version 1.
- It is spread over the four central lung cells, with the heart cell at half weight because it is bright in everyone.
- All edge weights are exactly version 5.
- The bias is reset to 4.8 to absorb the new offset. I guessed central brightness at about 0.55, so the threshold may be off in this pass. That does not affect AUROC.

**How I will judge it:**

- This pass shares 242 images with pass 5, where version 5 scored 0.8985.
- I keep brightness only if AUROC is clearly higher, by about 0.01 or more. Brightness is the feature most tied to one hospital's exposure settings, so a tie is not enough.
- The filter 0 row will show the class means of central-cell brightness directly: each contribution divided by 10. If the pneumonia mean is not higher, the opacity argument fails at this resolution and brightness stays out for good.

Rows 0 and 3 remain at zero weight on every filter.

**Predicted AUROC for this pass:** about 0.90. I think it is roughly even odds whether it lands above or below 0.8985.

```python
# readout_v6.py  (version 5 edge weights + brightness on the central lung cells; practice pass 8)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid for the edge/texture filters. Rows 0 and 3 (neck/shoulders/abdomen
    # and the black letterbox bars, a hospital artefact) get zero weight. Concentrated on the central
    # columns (always chest; perihilar and medial lung), lower lung row somewhat heavier; lateral
    # columns (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # Brightness mask (v6 test): central lung cells only; heart cell (row 2, col 2) at half weight
    # because it is bright in every child. Lateral cells excluded: their brightness depends on framing.
    central_bright = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])

    # column profiles (multiply the mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference cell value t, strength a in logits at the reference value, column profile, mask)
    design = {
        0:  (0.500, +5.0, flat,  central_bright),  # brightness: opacity / exposure normaliser (TEST)
        1:  (0.020, -1.0, heart, lung),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat,  lung),   # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat,  lung),   # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat,  lung),   # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left,  lung),   # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat,  lung),   # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right, lung),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat,  lung),   # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left,  lung),   # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat,  lung),   # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right, lung),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat,  lung),   # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left,  lung),   # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat,  lung),   # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right, lung),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof, base = design[f]
        mask = base * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: edge contributions on this practice set average about -12.0 (normal) and -8.2 (pneumonia),
    # midpoint about -10.1; central brightness guessed at about 0.55, i.e. about +5.5 logits.
    # 10.1 - 5.5, plus 0.2 towards pneumonia (the more common class).
    bias = 4.8
    return weights, float(bias)
```

## USER

PRACTICE PASS 8/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8937 | accuracy 0.8047 | sensitivity 0.8112 | specificity 0.7833
mean P(pneumonia): pneumonia images 0.7894, normal images 0.2487
practice_image_id,label,p_pneumonia
P02454,1,0.0172
P01235,0,0.5053
P05460,1,0.5706
P05121,1,0.9995
P04431,1,0.2622
P05569,1,0.9404
P02954,1,0.9878
P03116,1,0.9982
P05794,1,0.9456
P02396,1,0.9491
P02034,1,0.9893
P02763,1,0.9209
P01686,0,0.0708
P04081,1,0.2268
P01862,0,0.1123
P02953,1,0.9984
P05374,1,0.9905
P00791,0,0.2029
P04440,1,0.0612
P03413,1,0.6979
P05818,1,0.9937
P03083,1,0.8712
P04067,1,0.9748
P04990,1,0.9591
P01635,0,0.1354
P03634,1,0.9946
P03198,1,0.9557
P03303,1,0.9697
P02896,1,0.9241
P01036,0,0.2915
P02571,1,0.0630
P03637,1,0.9825
P01677,0,0.0039
P03859,1,0.3769
P02569,1,0.8189
P04159,1,0.9718
P02584,1,0.9895
P04290,1,0.9932
P03270,1,0.9328
P02873,1,0.8549
P04072,1,0.9534
P02132,1,0.4717
P05469,1,0.1230
P05028,1,0.9892
P03893,1,0.2731
P05587,1,0.4834
P04607,1,0.4969
P05241,1,0.9800
P00701,0,0.5275
P02267,1,0.7453
P02583,1,0.7480
P00661,0,0.0172
P02888,1,0.4972
P02987,1,0.9801
P01294,0,0.6510
P05793,1,0.9961
P03336,1,0.9896
P05239,1,0.9718
P01211,0,0.0240
P03730,1,0.6511
P03322,1,0.9626
P04339,1,0.9718
P02073,1,0.9825
P04452,1,0.9738
P02679,1,0.9849
P01984,1,0.1557
P03271,1,0.1320
P01883,0,0.1729
P04120,1,0.8729
P05126,1,0.9797
P01922,0,0.0912
P04088,1,0.1286
P01474,0,0.1060
P02169,1,0.9869
P01736,0,0.0509
P01783,0,0.4732
P05717,1,0.9912
P04637,1,0.9890
P01997,1,0.0119
P05106,1,0.9577
P01250,0,0.0300
P05125,1,0.9693
P02952,1,0.9957
P03665,1,0.9773
P01206,0,0.0663
P03725,1,0.9820
P01794,0,0.1547
P00620,0,0.5693
P00856,0,0.3699
P01728,0,0.0922
P04868,1,0.9725
P05517,1,0.1875
P01304,0,0.0341
P01479,0,0.0662
P04778,1,0.9894
P02081,1,0.9921
P03845,1,0.9252
P01279,0,0.0752
P04338,1,0.9407
P01313,0,0.3237
P02038,1,0.9756
P04105,1,0.9923
P03320,1,0.9909
P02268,1,0.9903
P04073,1,0.9925
P03438,1,0.9929
P01404,0,0.5929
P03840,1,0.9919
P05616,1,0.8072
P03372,1,0.6532
P05805,1,0.9805
P02095,1,0.9957
P00753,0,0.0682
P04066,1,0.0377
P03857,1,0.9856
P04341,1,0.5858
P03223,1,0.6449
P00639,0,0.1326
P01483,0,0.4379
P02784,1,0.9907
P04082,1,0.4965
P01821,0,0.1452
P04505,1,0.5004
P02556,1,0.1027
P05029,1,0.9984
P04834,1,0.9614
P04816,1,0.7246
P05304,1,0.9625
P02100,1,0.9965
P04952,1,0.9418
P02842,1,0.8420
P05494,1,0.8976
P02874,1,0.9839
P05737,1,0.9926
P04606,1,0.8696
P04257,1,0.9765
P05634,1,0.9957
P01028,0,0.1295
P04209,1,0.9411
P04815,1,0.7073
P03022,1,0.9932
P03295,1,0.9944
P04497,1,0.9967
P01342,0,0.1198
P03849,1,0.7900
P05209,1,0.9650
P00745,0,0.0986
P01035,0,0.5560
P02561,1,0.7964
P01422,0,0.1950
P02364,1,0.0735
P04938,1,0.9567
P05242,1,0.9813
P03316,1,0.9901
P05548,1,0.9020
P02913,1,0.9857
P03121,1,0.9491
P05030,1,0.9899
P01502,0,0.5132
P01300,0,0.1158
P00663,0,0.3573
P02916,1,0.9741
P05412,1,0.9966
P02645,1,0.9883
P04991,1,0.9381
P04311,1,0.0253
P01819,0,0.0358
P04259,1,0.9256
P02988,1,0.0193
P03856,1,0.9245
P01611,0,0.2097
P00946,0,0.2353
P00770,0,0.1016
P05612,1,0.9895
P05243,1,0.9898
P01258,0,0.1808
P04127,1,0.9685
P04968,1,0.9952
P05585,1,0.0025
P02181,1,0.9573
P05160,1,0.1549
P00954,0,0.5934
P03245,1,0.3798
P01013,0,0.3523
P04125,1,0.9280
P02369,1,0.4134
P03638,1,0.8663
P02384,1,0.2079
P05518,1,0.9866
P03848,1,0.0454
P02026,1,0.9256
P03196,1,0.9443
P04070,1,0.7265
P03779,1,0.0906
P01690,0,0.0071
P00803,0,0.0306
P04064,1,0.7898
P05128,1,0.9632
P04951,1,0.7568
P02570,1,0.5450
P04157,1,0.9991
P04279,1,0.9597
P05059,1,0.4392
P01681,0,0.1626
P01403,0,0.3592
P01615,0,0.0516
P02898,1,0.9449
P01010,0,0.8353
P04953,1,0.9267
P02619,1,0.8903
P05554,1,0.9963
P04779,1,0.7536
P02917,1,0.1124
P03669,1,0.9961
P03636,1,0.9953
P02680,1,0.9954
P03371,1,0.6970
P04069,1,0.9868
P03728,1,0.9101
P01660,0,0.1664
P00863,0,0.2093
P04435,1,0.8487
P05245,1,0.9078
P04210,1,0.8228
P03023,1,0.9485
P03847,1,0.9540
P05583,1,0.3918
P02074,1,0.9796
P04207,1,0.9147
P02644,1,0.9962
P01117,0,0.5254
P02512,1,0.9785
P04448,1,0.7308
P02965,1,0.1675
P04233,1,0.9198
P00648,0,0.7572
P05819,1,0.8427
P03453,1,0.8090
P03726,1,0.8031
P04608,1,0.2335
P04280,1,0.9639
P05210,1,0.7577
P00654,0,0.5839
P01522,0,0.0329
P04445,1,0.9971
P03663,1,0.9990
P01490,0,0.5845
P05207,1,0.1901
P03114,1,0.9248
P05251,1,0.9944
P00747,0,0.2295
P05356,1,0.9872
P03729,1,0.2760
P02494,1,0.9991
P02532,1,0.9726
P03781,1,0.9896
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42048,0.33257,0.206,0.000,+5.6769,+5.9340
1,Sobel x (vertical edges),0.02987,0.01908,0.069,0.000,-1.8910,-1.2426
2,Sobel y (horizontal edges),0.03775,0.02620,0.073,0.000,-2.7053,-1.8387
3,Laplacian,0.01435,0.00977,0.073,0.000,-1.0484,-0.7335
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00288,0.00218,0.176,0.000,-0.1698,-0.1292
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00365,0.00235,0.076,0.000,-0.2464,-0.1666
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00425,0.00313,0.097,0.000,-0.2978,-0.2069
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00380,0.00244,0.077,0.000,-0.2488,-0.1682
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00867,0.00615,0.124,0.000,-0.3917,-0.2813
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00808,0.00551,0.080,0.000,-0.6053,-0.4176
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01223,0.00873,0.076,0.000,-1.0625,-0.7337
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00827,0.00563,0.080,0.000,-0.6039,-0.4157
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00907,0.00648,0.109,0.000,-0.3108,-0.2237
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01037,0.00730,0.083,0.000,-0.7064,-0.4985
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01172,0.00840,0.074,0.000,-1.0380,-0.7279
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01054,0.00741,0.081,0.000,-0.7036,-0.4944

## FABLE52 (turn 8)

**PRACTICE PASS 8 result, then PRACTICE PASS 9**

## What the pass 8 report told me

- **Central brightness has the sign I argued for, but it did not help.** The filter 0 row gives central-lung brightness of 0.568 on normals and 0.593 on pneumonia. On the 242 images shared with pass 5, AUROC went from 0.8985 (version 5) to 0.8937.
- **Brightness is out for good.** I said I would keep it only for a clear gain of about 0.01. The class difference is about 0.25 logits, which is smaller than the film-to-film spread that brightness adds. All brightness weights go back to zero.
- **The edge filters behaved exactly as in pass 5**, as expected, since their weights were unchanged.

## Why I am changing the plan for this pass

Brightness was meant to correct for exposure, but it is the wrong tool. A film with low contrast gain has weak edges everywhere, and brightness measures the offset of a film, not its gain. A proper gain reference must itself be an edge response, taken where disease matters least.

Pass 4 identified such a place. Rib edges in the lateral columns fade only to 0.84 in pneumonia, against 0.65 in the central columns. Comparing passes 3 and 6 gives the same picture for Sobel y: about 0.79 lateral and 0.63 central.

So the lateral cells mostly measure how contrasty the film is, and the central cells measure that plus disease. This also matches the radiology: a hazy perihilar and medial lung beside still-crisp peripheral ribs suggests pneumonia, while a film that is soft everywhere suggests a soft film.

I had planned to test the vertical Gabors as a reference, but they are a weaker one (ratio 0.73–0.78), so I test the lateral cells first.

## The single change in this pass

- **Lateral lung cells (rows 1–2, columns 0 and 3) switch sign on all 15 edge filters.** Their mask value goes from +0.3 and +0.4 (same sign as the central cells) to −0.5. The readout now scores central crispness minus about half of lateral crispness.
- **Central-cell weights are exactly version 5.** I keep the version 5 normalising constant so that nothing else moves.
- **This is a partial correction, not a pure ratio.** A pure ratio would need about −1.4. I hold back because the lateral cells also contain arms and skin edges that vary with framing.
- **Bias set to 5.1.** I estimate the summed contributions at about −6 on normals and −3.5 on pneumonia. This is a rough estimate, so the threshold may be off in this pass; that does not affect AUROC.

**How I will judge it.** This pass shares 242 images with pass 6, where version 5 scored 0.8981.

- I keep the change only for a clear gain of about 0.01 or more.
- If AUROC falls, framing noise in the lateral cells outweighs the gain correction. I then return to version 5 and test lateral cells at exactly zero.

Rows 0 and 3 stay at zero weight on every filter.

**Predicted AUROC for this pass:** about 0.90. I am genuinely unsure of the direction.

```python
# readout_v7.py  (version 5 central weights; lateral lung cells as a film-contrast reference; practice pass 9)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Version 5 lung mask: used only to fix the normalising constant, so that the central-cell
    # weights in this version are exactly those of version 5.
    lung_v5 = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # Version 7 mask. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars, a hospital
    # artefact) stay at zero. Central columns unchanged. Lateral columns now enter with the OPPOSITE
    # sign (-0.5): their edges fade least in pneumonia, so they act as a reference for the overall
    # contrast of the film ("central lung crispness relative to peripheral rib crispness").
    lung = np.array([
        [ 0.0, 0.0,  0.0,  0.0],
        [-0.5, 1.0,  1.0, -0.5],
        [-0.5, 1.25, 1.1, -0.5],
        [ 0.0, 0.0,  0.0,  0.0],
    ])

    # column profiles (multiply the mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (tested twice; adds exposure noise, no gain)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        norm = (lung_v5 * colprof[None, :]).sum()      # version 5 normaliser (keeps central weights identical)
        mask = (lung * colprof[None, :]) / norm
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: with the lateral cells subtracted, the summed contributions are estimated at about
    # -6 (normal) and -3.5 (pneumonia); threshold placed slightly on the pneumonia side of the midpoint.
    bias = 5.1
    return weights, float(bias)
```

## USER

PRACTICE PASS 9/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9013 | accuracy 0.8242 | sensitivity 0.9016 | specificity 0.6301
mean P(pneumonia): pneumonia images 0.8420, normal images 0.4328
practice_image_id,label,p_pneumonia
P02407,1,0.9865
P03370,1,0.8857
P05635,1,0.9479
P02509,1,0.2580
P03350,1,0.9946
P02076,1,0.8388
P05810,0,0.7345
P02778,1,0.9185
P03458,1,0.9463
P03068,1,0.9102
P01396,0,0.1318
P01145,0,0.3197
P05774,1,0.9976
P00695,0,0.2394
P04080,1,0.9024
P03662,1,0.9805
P05718,1,0.6834
P05642,1,0.8643
P01675,0,0.2975
P05740,1,0.7653
P02182,1,0.8029
P03115,1,0.2576
P04160,1,0.9180
P04387,1,0.9609
P03495,1,0.8542
P04430,1,0.9619
P04489,1,0.9661
P01928,0,0.2313
P01903,0,0.0289
P01685,0,0.4214
P01303,0,0.4934
P00718,0,0.5284
P04427,1,0.8592
P02816,1,0.6101
P03855,1,0.5744
P04071,1,0.9820
P05166,1,0.8094
P03272,1,0.9304
P04488,1,0.9661
P01236,0,0.5733
P03393,1,0.9096
P01170,0,0.1915
P05056,1,0.9907
P05224,1,0.9536
P03318,1,0.9844
P04446,1,0.9644
P04444,1,0.9021
P05380,1,0.9762
P02781,1,0.9378
P03016,1,0.9007
P01059,0,0.1037
P04123,1,0.1563
P04091,1,0.9744
P02914,1,0.8811
P02079,1,0.9878
P05525,1,0.9831
P01550,0,0.3577
P02550,1,0.9880
P00768,0,0.3132
P01373,0,0.4671
P04090,1,0.9829
P04910,1,0.9603
P05725,1,0.9909
P01769,0,0.1852
P01692,0,0.2196
P02955,1,0.9782
P03086,1,0.9411
P04502,1,0.9685
P05167,1,0.8436
P05107,1,0.9119
P05804,1,0.9195
P01867,0,0.3343
P01498,0,0.3073
P03631,1,0.9658
P05032,1,0.9319
P02358,1,0.9394
P05225,1,0.9494
P02551,1,0.9892
P05580,1,0.9633
P05058,1,0.9876
P02164,1,0.2662
P00789,0,0.2846
P01198,0,0.6162
P00854,0,0.7834
P02915,1,0.8954
P01021,0,0.5221
P05641,1,0.9852
P01962,1,0.9869
P03373,1,0.9817
P04491,1,0.8358
P03222,1,0.8662
P02558,1,0.4460
P01111,0,0.6732
P03199,1,0.8260
P04340,1,0.9797
P04482,1,0.9713
P04310,1,0.9791
P05120,1,0.9738
P05027,1,0.9490
P05653,1,0.7429
P02068,1,0.9176
P04292,1,0.8475
P04988,1,0.9710
P03351,1,0.9496
P01508,0,0.8861
P02037,1,0.9940
P05252,1,0.9819
P05031,1,0.8110
P05159,1,0.7695
P05421,1,0.9565
P02178,1,0.8367
P01046,0,0.6676
P00749,0,0.1913
P03117,1,0.9117
P02067,1,0.9845
P01461,0,0.7206
P02972,1,0.9440
P01334,0,0.3255
P01689,0,0.3481
P01998,1,0.9050
P03454,1,0.6393
P04426,1,0.7436
P02476,1,0.9790
P05060,1,0.7853
P04500,1,0.9381
P04869,1,0.8262
P04208,1,0.2909
P02548,1,0.3547
P03780,1,0.9526
P02796,1,0.8221
P01399,0,0.4628
P04089,1,0.9892
P02131,1,0.3096
P04504,1,0.8726
P03542,1,0.9252
P01382,0,0.1532
P03727,1,0.9874
P00751,0,0.2894
P01326,0,0.4976
P01566,0,0.3681
P01603,0,0.0686
P04232,1,0.9795
P04837,1,0.9818
P03670,1,0.9409
P04603,1,0.9842
P01512,0,0.4793
P02365,1,0.6720
P02782,1,0.7437
P05270,1,0.9579
P02271,1,0.9919
P03635,1,0.9633
P03305,1,0.9119
P04623,1,0.8238
P00734,0,0.7519
P02798,1,0.9830
P02557,1,0.0446
P02398,1,0.4386
P02101,1,0.7451
P01238,0,0.0899
P04124,1,0.9424
P04946,1,0.8683
P02508,1,0.9946
P02540,1,0.9901
P04498,1,0.9565
P05537,1,0.9873
P03534,1,0.8698
P01817,0,0.2246
P03048,1,0.8494
P05823,1,0.5489
P05739,1,0.9840
P02477,1,0.6490
P05555,1,0.8128
P01804,0,0.7353
P00776,0,0.2744
P01141,0,0.2385
P02631,1,0.4197
P00684,0,0.0593
P00853,0,0.4288
P01176,0,0.0463
P00798,0,0.4380
P01005,0,0.6250
P00840,0,0.4779
P03315,1,0.9855
P04436,1,0.9747
P02027,1,0.5255
P01564,0,0.7283
P04503,1,0.9859
P01402,0,0.7300
P04450,1,0.8660
P01254,0,0.4305
P03087,1,0.9643
P01467,0,0.9549
P00748,0,0.2267
P05165,1,0.4168
P04429,1,0.9233
P03047,1,0.9665
P04119,1,0.5658
P03120,1,0.9243
P01971,1,0.9901
P03035,1,0.8038
P04428,1,0.9198
P04639,1,0.7607
P03129,1,0.6725
P02553,1,0.9583
P02360,1,0.7991
P04622,1,0.2259
P01941,0,0.9502
P01243,0,0.5120
P05673,1,0.9818
P05584,1,0.5010
P01698,0,0.2810
P04487,1,0.9554
P02620,1,0.4619
P04434,1,0.9735
P03069,1,0.5426
P02124,1,0.9924
P05055,1,0.9916
P01542,0,0.4634
P01800,0,0.4707
P01471,0,0.4032
P05615,1,0.9835
P00857,0,0.5290
P02783,1,0.6534
P01973,1,0.9093
P01171,0,0.5552
P04937,1,0.9927
P04439,1,0.8951
P04777,1,0.9600
P03243,1,0.7258
P01218,0,0.5590
P01150,0,0.0393
P03374,1,0.9585
P01390,0,0.5993
P02552,1,0.9773
P00977,0,0.7531
P02779,1,0.8685
P02361,1,0.2038
P05590,1,0.9678
P03516,1,0.9822
P00852,0,0.5220
P04833,1,0.9635
P03180,1,0.8610
P02897,1,0.9822
P02455,1,0.5465
P03892,1,0.9159
P04388,1,0.9603
P00874,0,0.5750
P05558,1,0.4909
P01454,0,0.7701
P00761,0,0.3869
P01805,0,0.6454
P03668,1,0.4353
P04104,1,0.8862
P05129,1,0.9765
P01586,0,0.3002
P02208,1,0.3979
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.41930,0.33774,0.210,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02961,0.01867,0.084,0.000,-0.8361,-0.4129
2,Sobel y (horizontal edges),0.03642,0.02604,0.093,0.000,-1.3526,-0.7354
3,Laplacian,0.01409,0.00971,0.096,0.000,-0.4147,-0.1974
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00287,0.00215,0.193,0.000,-0.0410,+0.0033
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00358,0.00232,0.097,0.000,-0.0905,-0.0368
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00413,0.00308,0.106,0.000,-0.1965,-0.1177
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00372,0.00241,0.100,0.000,-0.0799,-0.0364
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00851,0.00601,0.154,0.000,-0.0993,-0.0021
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00794,0.00545,0.094,0.000,-0.2440,-0.0955
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01215,0.00868,0.075,0.000,-0.6428,-0.3732
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00815,0.00555,0.098,0.000,-0.2159,-0.0936
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00893,0.00635,0.138,0.000,-0.0891,-0.0130
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01022,0.00723,0.097,0.000,-0.2991,-0.1210
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01165,0.00836,0.078,0.000,-0.5836,-0.3233
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01043,0.00731,0.098,0.000,-0.2688,-0.1163

## FABLE52 (turn 9)

**PRACTICE PASS 9 result, then PRACTICE PASS 10**

## What the pass 9 report told me

- **Subtracting the lateral cells was a tie, so I do not keep it.** On the 242 images shared with pass 6, AUROC went from 0.8981 (version 5) to 0.9013. That is +0.003, well inside noise and short of the clear gain of about 0.01 I asked for. The lateral cells go back to their version 5 weights (+0.3 and +0.4).
- **A better ratio of means did not buy a better ranking.** The pneumonia-to-normal contribution ratio improved from about 0.66 to about 0.50–0.55 for the Sobels. But the gap between class totals shrank from 3.9 to 2.8 logits, and the spread within each class did not shrink any faster.
- **The lateral cells are close to neutral.** Moving them from +0.3 to −0.5 barely changed AUROC, so they are neither a useful signal nor a useful film-contrast reference. Framing noise roughly cancels whatever gain correction they offer.
- **My bias estimate was off by about one logit.** The summed contributions were −5.45 on normals and −2.67 on pneumonia, not −6 and −3.5. That explains specificity 0.63 against sensitivity 0.90; it does not affect AUROC.

## What this pass tests: vertical-line Gabors as an in-place reference

The lateral reference failed partly because it sits in different cells with different content. The vertical-line Gabors (filters 4, 8, 12) are the one group that fades least in pneumonia within the central cells themselves (ratio 0.73–0.78, against 0.65–0.70 for everything else).

I have two reasons to think a positive weight could help:

1. **They mostly measure film contrast, not lung disease.** In the central columns they respond to the spine, trachea and mediastinal edges, which stay visible through haze. Rib stripes weaker than the vertical structure in the same cells points to disease; both weak points to a soft film.
2. **Perihilar streaks and tubes.** Streaky bronchovascular markings in viral pneumonia add vertical texture, and sick children more often have vertical lines and tubes over the mediastinum (examples 03 and 10).

**The single change from version 5:**

| Filter | Strength in version 5 | Strength in this pass |
|---|---|---|
| 4 (2.5 px vertical) | −0.2 | +0.2 |
| 8 (4 px vertical) | −0.3 | +0.4 |
| 12 (6 px vertical) | −0.3 | +0.4 |

- **The mask is unchanged**, so these filters stay on the same cells. All other weights are exactly version 5.
- **The correction is deliberately partial.** These filters still fade in pneumonia, so a large positive weight would cancel real signal.
- **Bias set to 8.5.** From the pass 7 contributions on this image set, I estimate the new class totals at about −9.9 on normals and −6.7 on pneumonia, with a midpoint near −8.3.

**How I will judge it.** This pass shares 242 images with pass 7, where version 5 scored 0.9167.

- I keep the flip only for a clear gain of about 0.01 or more.
- If it is a tie or a loss, the vertical Gabors return to their version 5 signs.

Rows 0 and 3 stay at zero weight on every filter, and brightness stays off.

**Predicted AUROC for this pass:** about 0.915. I am unsure of the direction; after two ties I expect a small effect either way.

```python
# readout_v8.py  (version 5 with the vertical-line Gabors flipped to a positive in-place reference; practice pass 10)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid (version 5). Rows 0 and 3 (neck/shoulders/abdomen and the black
    # letterbox bars, a hospital artefact) get zero weight. Concentrated on the central columns
    # (always chest; perihilar and medial lung), lower lung row somewhat heavier; lateral columns
    # (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (tested twice; adds exposure noise, no gain)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, +0.2, flat),    # Gabor 2.5 px, vertical lines: TEST as positive in-place reference
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, +0.4, flat),    # Gabor 4 px, vertical lines: TEST as positive in-place reference
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, +0.4, flat),    # Gabor 6 px, vertical lines: TEST as positive in-place reference
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: with the vertical Gabors positive, the summed contributions on this practice set are
    # estimated at about -9.9 (normal) and -6.7 (pneumonia); threshold slightly on the pneumonia side.
    bias = 8.5
    return weights, float(bias)
```

## USER

PRACTICE PASS 10/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.9200 | accuracy 0.8398 | sensitivity 0.8272 | specificity 0.8769
mean P(pneumonia): pneumonia images 0.7843, normal images 0.2700
practice_image_id,label,p_pneumonia
P05407,1,0.9195
P04336,1,0.9236
P04337,1,0.9435
P04950,1,0.8331
P05244,1,0.9933
P02391,1,0.9856
P02549,1,0.1094
P03353,1,0.9586
P01558,0,0.3619
P05054,1,0.9765
P01773,0,0.4485
P01257,0,0.2963
P03633,1,0.8864
P03383,1,0.5229
P05368,1,0.5813
P01379,0,0.3330
P01110,0,0.1597
P04289,1,0.2273
P05155,1,0.9438
P05776,1,0.3991
P01743,0,0.4960
P01190,0,0.4224
P04389,1,0.9394
P03861,1,0.4797
P05338,1,0.7152
P02740,1,0.7694
P03241,1,0.8847
P04605,1,0.2463
P03783,1,0.3128
P01107,0,0.1750
P04604,1,0.8820
P05699,1,0.2942
P02496,1,0.1862
P05502,1,0.9866
P00678,0,0.0554
P03021,1,0.9323
P05357,1,0.4101
P05746,1,0.9900
P01914,0,0.2003
P04908,1,0.9039
P04433,1,0.9815
P05168,1,0.9527
P03118,1,0.5246
P03891,1,0.9176
P02974,1,0.2789
P00698,0,0.5140
P01548,0,0.5693
P03352,1,0.9404
P05696,1,0.5675
P02353,1,0.1121
P01763,0,0.0830
P02163,1,0.9040
P00775,0,0.2036
P02179,1,0.7780
P05811,0,0.4773
P04437,1,0.8181
P01654,0,0.2304
P02053,1,0.8512
P03514,1,0.8939
P03434,1,0.9845
P01287,0,0.2673
P03126,1,0.5791
P01915,0,0.2049
P05775,1,0.4170
P05570,1,0.8017
P05057,1,0.8806
P00760,0,0.0917
P04940,1,0.7982
P04256,1,0.6936
P04906,1,0.9389
P03664,1,0.9074
P04954,1,0.7515
P04078,1,0.8387
P05269,1,0.9184
P00952,0,0.1337
P05809,0,0.5102
P04939,1,0.9134
P04495,1,0.9610
P05821,1,0.9796
P01172,0,0.0742
P03015,1,0.9705
P00821,0,0.0238
P01401,0,0.1136
P03024,1,0.9224
P05105,1,0.8214
P01118,0,0.1602
P03846,1,0.9408
P00665,0,0.0196
P05240,1,0.9919
P02183,1,0.9898
P03027,1,0.9496
P01570,0,0.5983
P02533,1,0.3021
P04609,1,0.8849
P04970,1,0.9677
P03860,1,0.1843
P04499,1,0.9819
P03304,1,0.9435
P02531,1,0.2174
P04468,1,0.9375
P02397,1,0.7657
P01128,0,0.4774
P00628,0,0.0411
P02682,1,0.7403
P03858,1,0.7240
P03894,1,0.9161
P05130,1,0.7317
P02273,1,0.9330
P03242,1,0.8785
P04835,1,0.9714
P04814,1,0.8892
P04432,1,0.7443
P03028,1,0.9771
P05226,1,0.5745
P05127,1,0.9155
P04079,1,0.9854
P04955,1,0.3857
P02180,1,0.8245
P04501,1,0.9702
P02504,1,0.5766
P02300,1,0.8052
P04836,1,0.0852
P02743,1,0.7449
P03244,1,0.7217
P04126,1,0.9166
P04443,1,0.7987
P05516,1,0.8548
P03025,1,0.9415
P01360,0,0.0504
P03317,1,0.7840
P02339,1,0.8565
P02973,1,0.9576
P04947,1,0.3104
P00729,0,0.2388
P01931,0,0.1550
P03355,1,0.8943
P04447,1,0.9723
P02554,1,0.9925
P04451,1,0.5591
P03036,1,0.7778
P00862,0,0.2544
P02408,1,0.4476
P05672,1,0.9188
P05738,1,0.9753
P05369,1,0.9885
P03319,1,0.4379
P00816,0,0.0823
P01533,0,0.3242
P01735,0,0.1694
P03639,1,0.9157
P05586,1,0.9869
P00679,0,0.2137
P04490,1,0.9545
P01047,0,0.5019
P02052,1,0.4664
P03026,1,0.8020
P02191,1,0.9925
P05208,1,0.9866
P02797,1,0.8946
P03782,1,0.8969
P00638,0,0.0569
P05808,0,0.8286
P04904,1,0.9427
P02152,1,0.9901
P01972,1,0.9879
P03839,1,0.9311
P03632,1,0.9883
P04483,1,0.9138
P02362,1,0.7677
P02368,1,0.9440
P05807,1,0.9555
P03072,1,0.2778
P03181,1,0.3233
P02272,1,0.9795
P05358,1,0.8658
P01963,1,0.9384
P02207,1,0.8665
P04467,1,0.9285
P02911,1,0.9397
P01109,0,0.1781
P00861,0,0.1913
P03354,1,0.8715
P02033,1,0.7630
P01381,0,0.0148
P00802,0,0.0167
P03294,1,0.9327
P00858,0,0.2560
P04936,1,0.9790
P02777,1,0.8886
P02555,1,0.9901
P02185,1,0.9651
P02080,1,0.8507
P01678,0,0.4904
P01119,0,0.2801
P01032,0,0.1518
P04867,1,0.9543
P00866,0,0.2236
P03929,1,0.3462
P04602,1,0.8942
P03392,1,0.8893
P04128,1,0.3646
P04438,1,0.9539
P05806,1,0.8351
P03269,1,0.8278
P05654,1,0.5337
P05161,1,0.8381
P01388,0,0.0346
P00687,0,0.3727
P01658,0,0.1037
P04907,1,0.9807
P02383,1,0.6872
P02630,1,0.4699
P02752,1,0.8767
P03017,1,0.9339
P01252,0,0.3163
P04309,1,0.8185
P04909,1,0.9792
P01801,0,0.4031
P05408,1,0.9824
P05318,1,0.2922
P03263,1,0.6847
P04260,1,0.9202
P02912,1,0.9891
P04638,1,0.3848
P04158,1,0.9585
P00728,0,0.1826
P04989,1,0.9624
P04449,1,0.4954
P04258,1,0.2857
P03014,1,0.9478
P02681,1,0.9518
P05422,1,0.2160
P02359,1,0.9541
P01707,0,0.5102
P01856,0,0.0118
P05773,1,0.9941
P01978,1,0.9935
P00855,0,0.4521
P04621,1,0.8927
P01023,0,0.1597
P01126,0,0.4798
P03013,1,0.9707
P03533,1,0.9235
P04969,1,0.8469
P01513,0,0.2790
P01950,0,0.9325
P05442,1,0.2149
P05026,1,0.9399
P01444,0,0.3027
P02184,1,0.9320
P03182,1,0.8578
P05375,1,0.9529
P01543,0,0.4543
P02503,1,0.1769
P00746,0,0.1349
P04905,1,0.9465
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42132,0.33109,0.193,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.02902,0.01851,0.074,0.000,-1.8292,-1.2142
2,Sobel y (horizontal edges),0.03678,0.02557,0.063,0.000,-2.6414,-1.7402
3,Laplacian,0.01393,0.00968,0.091,0.000,-1.0214,-0.7184
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00282,0.00217,0.204,0.000,+0.1647,+0.1290
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00357,0.00232,0.090,0.000,-0.2424,-0.1640
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00415,0.00301,0.100,0.000,-0.2888,-0.1964
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00367,0.00241,0.090,0.000,-0.2436,-0.1653
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00837,0.00607,0.152,0.000,+0.5033,+0.3695
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00793,0.00542,0.081,0.000,-0.5940,-0.4057
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01202,0.00851,0.072,0.000,-1.0364,-0.7005
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00800,0.00553,0.087,0.000,-0.5866,-0.4047
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00879,0.00639,0.132,0.000,+0.3997,+0.2921
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01017,0.00718,0.084,0.000,-0.6916,-0.4820
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01153,0.00822,0.072,0.000,-1.0117,-0.6963
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01024,0.00727,0.090,0.000,-0.6821,-0.4798

## FABLE52 (turn 10)

**PRACTICE PASS 11**

## What the pass 10 report told me

- **Flipping the vertical Gabors was a tie, so I do not keep it.** On the 242 images shared with pass 7, AUROC went from 0.9167 (version 5) to 0.9200. That is +0.003, inside noise and short of the clear gain of about 0.01 I asked for. Filters 4, 8 and 12 return to their version 5 negative signs.
- **The class gap shrank without the ranking changing.** The summed contributions were −9.8 on normals and −6.6 on pneumonia (I had estimated −9.9 and −6.7). The gap fell from about 3.7 logits under version 5 to 3.2.
- **I am closing the exposure-correction line.** Three references have now been tested: central brightness (−0.005), lateral rib edges (+0.003) and in-place vertical lines (+0.003). None gave a clear gain, so I conclude a linear reference cannot remove the film-to-film contrast spread with these filters.

Version 5 remains the best readout. The only change that produced a clear, repeatable gain was *where* I look: the central-column mask gave about +0.02 to +0.03 on two image sets.

## What this pass tests: more weight on the lower lung row

This is the one "where" question I have not yet followed up. In pass 4 the diagonal Gabors faded to about 0.71 in the lower lung row and only to about 0.78 in the upper row. That fits the radiology: childhood pneumonia favours the lower and perihilar zones, and row 2 also holds the heart border and medial diaphragm, which consolidation erases. Version 5 leans only mildly towards row 2.

**The single change from version 5** is the central-column weights of the mask:

| Cell | Version 5 | This pass |
|---|---|---|
| Row 1, columns 1–2 | 1.0, 1.0 | 0.6, 0.6 |
| Row 2, columns 1–2 | 1.25, 1.1 | 1.6, 1.45 |
| Lateral cells (both rows) | 0.3, 0.4 | unchanged |

- **Share of weight on row 2** rises from about 55% to about 68%.
- **The shift is deliberately moderate.** A readout resting on a single row would depend more on how high the chest sits in the frame, which can differ at another hospital.
- **Everything else is exactly version 5:** filter strengths and signs, column profiles, brightness off, and rows 0 and 3 at zero.
- **Bias set to 10.4.** Lower-row cells run about 5% higher than the lung average, so I expect class totals near −12.2 and −8.3 on this image set.

**How I will judge it.** The version 5 baseline for this image set is 0.8985 from pass 5. Pass 11 shares only about 228 of its 256 images with pass 5, so the comparison is slightly looser than before.

- I keep the change only for a clear gain of about 0.01 or more, with the contribution ratios also falling below their version 5 values of about 0.66–0.70.
- If it is a tie or a loss, I return to version 5 and will most likely submit it as final. The better-balanced mask is the safer choice across hospitals.

**Predicted AUROC for this pass:** about 0.90, with a small effect in either direction.

```python
# readout_v9.py  (version 5 with the central weight shifted towards the lower lung row; practice pass 11)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars,
    # a hospital artefact) get zero weight. Concentrated on the central columns (always chest;
    # perihilar and medial lung). v9 TEST: central weight shifted towards the lower lung row
    # (lower/perihilar zones, heart border, medial diaphragm), about 68% of the mask on row 2
    # instead of about 55%. Lateral columns (arms, skin edges, markers, framing) unchanged and small.
    lung = np.array([
        [0.0, 0.0, 0.0,  0.0],
        [0.3, 0.6, 0.6,  0.3],
        [0.4, 1.6, 1.45, 0.4],
        [0.0, 0.0, 0.0,  0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (tested twice; adds exposure noise, no gain)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: summed edge contributions expected near -12.2 (normal) and -8.3 (pneumonia) on this
    # practice set; threshold placed slightly on the pneumonia side of the midpoint.
    bias = 10.4
    return weights, float(bias)
```

## USER

PRACTICE PASS 11/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8926 | accuracy 0.8281 | sensitivity 0.8256 | specificity 0.8361
mean P(pneumonia): pneumonia images 0.7929, normal images 0.2692
practice_image_id,label,p_pneumonia
P04496,1,0.3004
P00797,0,0.0411
P04068,1,0.9928
P01662,0,0.1968
P02776,1,0.6201
P01122,0,0.6165
P03122,1,0.6634
P02392,1,0.1765
P05745,1,0.6272
P01314,0,0.0233
P02270,1,0.9787
P03349,1,0.9496
P01274,0,0.1856
P03034,1,0.9986
P02454,1,0.0347
P01235,0,0.4959
P05460,1,0.6886
P05121,1,0.9980
P04431,1,0.2796
P05569,1,0.9328
P02954,1,0.9505
P03116,1,0.9931
P05794,1,0.8886
P02396,1,0.9512
P02034,1,0.9758
P02763,1,0.9154
P01686,0,0.1221
P04081,1,0.4272
P01862,0,0.1343
P02953,1,0.9931
P05374,1,0.9930
P00791,0,0.1738
P04440,1,0.0632
P03413,1,0.8530
P05818,1,0.9821
P03083,1,0.6501
P04067,1,0.9682
P04990,1,0.9781
P01635,0,0.1319
P03634,1,0.9936
P03198,1,0.9478
P03303,1,0.9519
P02896,1,0.9587
P01036,0,0.3598
P02571,1,0.0657
P03637,1,0.9490
P01677,0,0.0113
P03859,1,0.4314
P02569,1,0.8117
P04159,1,0.9807
P02584,1,0.9785
P04290,1,0.9960
P03270,1,0.9397
P02873,1,0.8506
P04072,1,0.9713
P02132,1,0.4672
P05469,1,0.1064
P05028,1,0.9912
P03893,1,0.4004
P05587,1,0.6749
P04607,1,0.7042
P05241,1,0.9845
P00701,0,0.4600
P02267,1,0.8599
P02583,1,0.6971
P00661,0,0.0576
P02888,1,0.5335
P02987,1,0.9765
P01294,0,0.5055
P05793,1,0.9925
P03336,1,0.9598
P05239,1,0.9799
P01211,0,0.0265
P03730,1,0.9514
P03322,1,0.9261
P04339,1,0.9895
P02073,1,0.9615
P04452,1,0.9898
P02679,1,0.9642
P01984,1,0.3668
P03271,1,0.0851
P01883,0,0.2544
P04120,1,0.8025
P05126,1,0.9855
P01922,0,0.2299
P04088,1,0.1958
P01474,0,0.1182
P02169,1,0.9543
P01736,0,0.0557
P01783,0,0.4889
P05717,1,0.9883
P04637,1,0.9917
P01997,1,0.0431
P05106,1,0.9166
P01250,0,0.0863
P05125,1,0.9814
P02952,1,0.9848
P03665,1,0.9712
P01206,0,0.0899
P03725,1,0.9888
P01794,0,0.2219
P00620,0,0.5447
P00856,0,0.4243
P01728,0,0.0550
P04868,1,0.9291
P05517,1,0.1733
P01304,0,0.1123
P01479,0,0.1292
P04778,1,0.9798
P02081,1,0.9926
P03845,1,0.9889
P01279,0,0.0765
P04338,1,0.9743
P01313,0,0.5582
P02038,1,0.8744
P04105,1,0.9936
P03320,1,0.9874
P02268,1,0.9907
P04073,1,0.9710
P03438,1,0.9894
P01404,0,0.6431
P03840,1,0.9932
P05616,1,0.6371
P03372,1,0.8809
P05805,1,0.9823
P02095,1,0.9919
P00753,0,0.0510
P04066,1,0.0815
P03857,1,0.9897
P04341,1,0.4498
P03223,1,0.4036
P00639,0,0.2094
P01483,0,0.3944
P02784,1,0.9742
P04082,1,0.4274
P01821,0,0.2074
P04505,1,0.6203
P02556,1,0.0472
P05029,1,0.9977
P04834,1,0.9430
P04816,1,0.7557
P05304,1,0.9931
P02100,1,0.9962
P04952,1,0.9264
P02842,1,0.6779
P05494,1,0.9619
P02874,1,0.9721
P05737,1,0.9759
P04606,1,0.9375
P04257,1,0.9385
P05634,1,0.9862
P01028,0,0.1892
P04209,1,0.9005
P04815,1,0.9425
P03022,1,0.9762
P03295,1,0.9862
P04497,1,0.9923
P01342,0,0.1237
P03849,1,0.8517
P05209,1,0.9824
P00745,0,0.1465
P01035,0,0.5679
P02561,1,0.6712
P01422,0,0.3045
P02364,1,0.0828
P04938,1,0.9708
P05242,1,0.9862
P03316,1,0.9776
P05548,1,0.8693
P02913,1,0.9793
P03121,1,0.9334
P05030,1,0.9933
P01502,0,0.6267
P01300,0,0.2127
P00663,0,0.3921
P02916,1,0.9867
P05412,1,0.9957
P02645,1,0.9840
P04991,1,0.9376
P04311,1,0.1015
P01819,0,0.0672
P04259,1,0.8596
P02988,1,0.0273
P03856,1,0.9385
P01611,0,0.2940
P00946,0,0.2516
P00770,0,0.1614
P05612,1,0.9684
P05243,1,0.9943
P01258,0,0.2489
P04127,1,0.9662
P04968,1,0.9848
P05585,1,0.0089
P02181,1,0.9103
P05160,1,0.1577
P00954,0,0.6365
P03245,1,0.5565
P01013,0,0.4886
P04125,1,0.9354
P02369,1,0.7227
P03638,1,0.9788
P02384,1,0.1689
P05518,1,0.9909
P03848,1,0.0485
P02026,1,0.9114
P03196,1,0.8493
P04070,1,0.9565
P03779,1,0.1690
P01690,0,0.0165
P00803,0,0.0736
P04064,1,0.8546
P05128,1,0.9653
P04951,1,0.9031
P02570,1,0.3988
P04157,1,0.9961
P04279,1,0.9704
P05059,1,0.4006
P01681,0,0.2271
P01403,0,0.3355
P01615,0,0.1387
P02898,1,0.9413
P01010,0,0.9040
P04953,1,0.9486
P02619,1,0.8168
P05554,1,0.9789
P04779,1,0.7347
P02917,1,0.1073
P03669,1,0.9968
P03636,1,0.9942
P02680,1,0.9847
P03371,1,0.7693
P04069,1,0.9743
P03728,1,0.9745
P01660,0,0.1635
P00863,0,0.2809
P04435,1,0.9680
P05245,1,0.8649
P04210,1,0.6242
P03023,1,0.9518
P03847,1,0.9572
P05583,1,0.5544
P02074,1,0.9476
P04207,1,0.9471
P02644,1,0.9862
P01117,0,0.4811
P02512,1,0.9813
P04448,1,0.9675
P02965,1,0.2345
P04233,1,0.8042
P00648,0,0.5944
P05819,1,0.8436
P03453,1,0.8948
P03726,1,0.9527
P04608,1,0.2388
P04280,1,0.9453
P05210,1,0.6408
FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)
filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia
0,brightness (mean),0.42172,0.33184,0.203,0.000,+0.0000,+0.0000
1,Sobel x (vertical edges),0.03002,0.01912,0.069,0.000,-1.8562,-1.2033
2,Sobel y (horizontal edges),0.03803,0.02634,0.074,0.000,-2.5849,-1.7861
3,Laplacian,0.01447,0.00978,0.071,0.000,-1.0231,-0.7149
4,Gabor, wavelength 2.5 px, waves along 0 deg,0.00290,0.00218,0.172,0.000,-0.1691,-0.1274
5,Gabor, wavelength 2.5 px, waves along 45 deg,0.00367,0.00236,0.077,0.000,-0.2438,-0.1641
6,Gabor, wavelength 2.5 px, waves along 90 deg,0.00427,0.00315,0.097,0.000,-0.2868,-0.1993
7,Gabor, wavelength 2.5 px, waves along 135 deg,0.00383,0.00246,0.079,0.000,-0.2415,-0.1635
8,Gabor, wavelength 4.0 px, waves along 0 deg,0.00871,0.00615,0.124,0.000,-0.3887,-0.2767
9,Gabor, wavelength 4.0 px, waves along 45 deg,0.00813,0.00553,0.082,0.000,-0.6010,-0.4114
10,Gabor, wavelength 4.0 px, waves along 90 deg,0.01234,0.00876,0.077,0.000,-1.0302,-0.7119
11,Gabor, wavelength 4.0 px, waves along 135 deg,0.00833,0.00565,0.080,0.000,-0.5860,-0.4039
12,Gabor, wavelength 6.0 px, waves along 0 deg,0.00912,0.00649,0.108,0.000,-0.3075,-0.2199
13,Gabor, wavelength 6.0 px, waves along 45 deg,0.01043,0.00732,0.085,0.000,-0.7008,-0.4908
14,Gabor, wavelength 6.0 px, waves along 90 deg,0.01183,0.00843,0.075,0.000,-1.0093,-0.7080
15,Gabor, wavelength 6.0 px, waves along 135 deg,0.01063,0.00742,0.081,0.000,-0.6839,-0.4809

## FABLE52 (turn 11)

**FINAL**

## Pass 11 result and decision

- **Shifting weight to the lower lung row did not help, so I do not keep it.** AUROC was 0.8926, against 0.8985 for version 5 on a largely shared image set (about 228 of 256 images). That is a tie or slight loss.
- **The final readout is version 5 with one bias adjustment.** Its weights scored 0.8985, 0.8981 and 0.9167 on the three practice sets (passes 5, 6, 7).
- **I stop at 11 of 20 passes.** The last four single-change tests were all ties or losses, and further small changes would mostly fit noise in 782 practice images.

## What I saw in the examples and how it shaped the design

- **Normal lungs are dark with crisp ribs and a sharp heart border.** Pneumonia lungs are hazier, with ribs and heart border washed out. So the readout measures edge strength in the lungs, and less edge means pneumonia.
- **The lungs occupy grid rows 1–2.** The spine sits on the boundary between columns 1 and 2, and the heart is mainly in row 2, column 2.
- **Wide pneumonia films get black bars at top and bottom.** This is a framing artefact of this hospital, so rows 0 and 3 have zero weight on every filter. The filter report suggests those rows would raise the practice AUROC, but I inferred that from brightness averages and did not test it.

## The readout

- **Filters used:** all 15 edge and texture filters (1–15), every one with a negative sign. The largest weights are on Sobel y and the horizontal Gabors (rib edges), then Sobel x and the diagonal Gabors. The 2.5 px Gabors and vertical Gabors have small weights.
- **Brightness (filter 0):** zero weight. I tested it twice and it added exposure noise without a gain.
- **Cells used:** rows 1–2 only, concentrated on the central columns, with the lower row slightly heavier and the lateral cells at a small weight:

  ```
  row 1:  0.3   1.0   1.0   0.3
  row 2:  0.4   1.25  1.1   0.4
  ```

- **Column emphasis within that mask:**
  - "/" Gabors lean to the image-left lung and "\" Gabors to the image-right lung, following the rib slope.
  - Sobel x leans to column 2, because it fires on bright-left to dark-right transitions, which is the heart border against the left lung.
- **Bias: 10.2.** Under version 5 the summed contributions averaged about −11.9 on normal and −8.1 on pneumonia practice images. I chose a round constant just on the pneumonia side of the midpoint (about −10.0). This is the one number set directly from practice class totals. Version 5 was run only with biases 10.8 and 10.5, so sensitivity and specificity at 10.2 are untested; the bias cannot change AUROC.

## Every pass used

| Pass | Change | Why | Result | Kept? |
|---|---|---|---|---|
| 1 | Version 1: lung mask on rows 1–2, edges negative, brightness positive | Initial design from the examples | 0.872 | Starting point |
| 2 | Brightness removed | Its lung-cell contribution was equal in both classes | 0.881 (different images) | Yes |
| 3 | Vertical Gabors moved to central columns; Sobel x column 3 cut | Their contribution ratios were the weakest | 0.871 (different images); ratios improved as predicted | Yes |
| 4 | Region test: central or lateral columns, upper or lower row | To find where the signal sits | 0.895, against 0.872 for version 1 on shared images; central columns much better than lateral, lower row somewhat better | Informed version 5 |
| 5 | Version 5: central-column mask; Sobel x on the heart border | Result of the pass 4 test | 0.8985, against 0.881 for version 2 on shared images | Yes |
| 6 | No change | Baseline on the third image set | 0.898, against 0.871 for version 3 on shared images | n/a |
| 7 | Bias 10.8 to 10.5 only | Threshold leaned towards pneumonia; baseline on the first set | 0.917 | Bias direction kept |
| 8 | Brightness on central lung cells, positive | Opacity and exposure-correction idea | 0.894, against 0.8985 | No |
| 9 | Lateral cells with opposite sign | Film-contrast reference idea | 0.901, against 0.898 (tie) | No |
| 10 | Vertical Gabors flipped positive | In-place contrast reference idea | 0.920, against 0.917 (tie) | No |
| 11 | More weight on the lower lung row | Follow-up of the pass 4 row result | 0.893, against 0.8985 | No |

All comparisons are on about 242 shared images of 256 (about 228 for pass 11), so differences under about 0.01 are noise. No weight was computed from the reports. The mask and the bias were design decisions made after reading them.

## Predicted AUROC

- **Held-out X-rays from the same hospital:** about 0.90.
- **X-rays from the different hospital:** about 0.80–0.88. The readout is essentially one "lung contrast" measure, and it will shift with that hospital's exposure and processing. The 0.5 threshold may be poorly placed there even if the ranking holds.

```python
# readout_final.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars,
    # a hospital framing artefact) get zero weight. Concentrated on the central columns (always chest;
    # perihilar and medial lung) with the lower lung row slightly heavier; lateral columns
    # (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (tested twice; exposure noise, no gain)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: round constant placing the threshold between the summed edge contributions of crisp
    # (normal, about -12) and hazy (pneumonia, about -8) lungs, just on the pneumonia side.
    bias = 10.2
    return weights, float(bias)
```