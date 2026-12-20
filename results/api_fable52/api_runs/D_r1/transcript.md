## USER (prompt, 17 images attached)

This is the same task as below (including the 16 attached example images), with one difference. You may run up to **20 practice forward passes** before you submit your final weights. A practice pass works like this: you send me a complete weights file; I run your network once, with no training, on 256 practice images of children who are NOT in the scoring set (each pass uses the next 256 of 782 practice images, cycling); I send back AUROC, accuracy, sensitivity, specificity, the mean P(pneumonia) for each class, and a per-image table of practice-image id, true label and your network's P(pneumonia). You will never see the practice images themselves (only the 16 attached examples).

Rules for the practice passes:
- Every change to the weights must be one you design and can explain (for example "conv1 filter 3 responds to the black padding bars, so I set its fc weights to zero"). Do not run any optimisation, gradient estimation, finite differences, random search or automated loop over the practice outputs, and do not set weights by fitting to the per-image scores.
- Keep a change only if it helps, as you judge from the practice results.
- Say "PRACTICE PASS n" with each file you want run, and "FINAL" with the file to be scored. The scoring set is used exactly once, on the FINAL file.
- With your FINAL file, list every pass you used and what you changed and why.

---

You will write, by hand, every weight of a small convolutional neural network that detects pneumonia in frontal chest X-rays. No training of any kind will happen: no loss function, no gradients, no optimisation, no tools, and no feedback other than the practice passes described above. Your weights will be loaded exactly as you write them and scored once on X-rays you will never see, including X-rays from a different hospital.

## What you can look at

Attached are 16 labelled example X-rays: 8 NORMAL and 8 PNEUMONIA (the label is in each file name; `examples_contact_sheet.png` shows all 16 together). Each one is exactly what the network receives as input. Use them to see what the inputs look like (brightness, contrast, where the lungs sit in the frame, what pneumonia looks like at this resolution) and design your weights from that, together with any medical, radiological and image-processing knowledge you have. Do not try to fit weights to these 16 images numerically; they are examples to look at, not training data.

## How every image is prepared before it reaches the network

1. The original X-ray (any size or aspect ratio) is converted to single-channel grayscale, 8-bit.
2. It is padded to a square with black (value 0) bars, centred, on the shorter side.
3. The square is resized to 224 × 224 pixels.
4. The network receives it as values in [0, 1]: 0 = black, 1 = white.

No augmentation, flipping or cropping is applied at scoring time.

## The network (PyTorch, exactly as it will run)

```python
class WrittenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, stride=2, padding=2)    # zero padding
        self.conv2 = nn.Conv2d(16, 32, 3, stride=1, padding=1)   # zero padding
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Linear(512, 1)

    def forward(self, g):                          # g: [B, 1, 224, 224], values in [0, 1]
        h = F.max_pool2d(F.relu(self.conv1(g)), 2) # [B, 16, 56, 56]
        h = F.max_pool2d(F.relu(self.conv2(h)), 2) # [B, 32, 28, 28]
        h = self.pool(h)                            # [B, 32, 4, 4]: the mean over a 4 x 4 grid of 7 x 7 cells
        h = torch.flatten(h, 1)                     # [B, 512]; index = channel * 16 + row * 4 + col
        return self.fc(h)                           # logit; P(pneumonia) = sigmoid(logit)
```

Parameter shapes (5,569 numbers in total):

| name | shape |
|---|---|
| conv1.weight | [16, 1, 5, 5] |
| conv1.bias | [16] |
| conv2.weight | [32, 16, 3, 3] |
| conv2.bias | [32] |
| fc.weight | [1, 512] |
| fc.bias | [1] |

Conventions: conv weights are [out_channel, in_channel, kernel_row, kernel_col]; PyTorch convolution is cross-correlation (no kernel flip). Row 0 of the 4 × 4 grid is the top of the image; column 0 is the image's left side, which by radiographic convention is the patient's right.

## How your weights will be scored

Primary metric: AUROC. Also reported: accuracy at P = 0.5, sensitivity (pneumonia recall) and specificity (normal recall). Your network will be compared with the same architecture trained by gradient descent and with larger trained networks, on held-out X-rays and on X-rays from a different hospital.

## What to send back

One Python file, and nothing else in a code block:

```python
# weights_examples_practice_vN.py  (or weights_examples_practice_final.py)
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    ...
    return {
        "conv1.weight": ..., "conv1.bias": ...,
        "conv2.weight": ..., "conv2.bias": ...,
        "fc.weight": ..., "fc.bias": ...,
    }
```

Rules for the file: it may import only `numpy` and `math`; it must not read or write files, use the network, or use random numbers (every value must follow from a formula or constant you chose); it must return exactly the six arrays above.

Before the code, explain in plain language: what you saw in the example images that shaped your design, what each conv1 filter detects, what each conv2 channel combines, which 4 × 4 grid cells and channels the final layer weighs and why, and how you set the bias. Then give your own prediction of the AUROC you expect.

## FABLE52 (turn 0)

**PRACTICE PASS 1**

I have not run anything yet, so every magnitude below is estimated by eye from the 16 examples. I expect the bias, at least, to need correcting after this pass.

## What I saw in the examples

- **Normal films** (02, 04, 05, 08, 11): the lungs are dark (about 0.15–0.3) and crossed by crisp bright ribs. The heart, diaphragm and chest-wall borders are sharp.
- **Typical pneumonia films** (03, 06, 10, 15, 16): the lungs are a veiled mid-grey (about 0.35–0.5), the ribs are faint, the heart and diaphragm borders are blurred, and the lower zones are whiter.
- **Hard pneumonia cases** (07, 09): these look nearly as crisp and dark as the normals, so I expect to miss some of this kind.
- **Where the lungs sit**: almost entirely in grid rows 1–2. The mediastinum straddles columns 1 and 2; columns 0 and 3 hold the lateral lung, chest wall and arms.
- **Black bars**: letterbox bars sit in rows 0 and 3 and appear in both classes. Bar size will not transfer to another hospital, so I measure it only to cancel its side effects and give it no weight of its own.

## conv1 filters (5×5)

| Filter | What it computes | Purpose |
|---|---|---|
| 0 | 5×5 mean brightness m | local brightness |
| 2 | relu(0.8 − 16m) | true black (m < 0.05): padding bars and masked background |
| 3, 4 | relu(0.42 − m), relu(0.27 − m) | their difference is a saturating "dark like aerated lung" ramp |
| 5–8 | relu(m − t), t = 0.30, 0.42, 0.60, 0.72 | conv2 builds a mid-grey band (plateau 0.42–0.60) and a bright ramp (0.60–0.72) from these |
| 9, 10 | vertical gradient, both polarities (a unit step gives 1) | rib edges, diaphragm |
| 11, 12 | horizontal gradient, both polarities | heart and mediastinal borders, chest wall |
| 13, 14 | centre-surround (3×3 mean minus 5×5 mean), on and off | fine detail and sharpness |
| 1, 15 | zero | spare |

## conv2 channels

Every edge or darkness channel subtracts the black detector over its 3×3 neighbourhood, so bars and their edges are suppressed.

| Channel | What it combines | Expected in |
|---|---|---|
| 0 | dark lung: dark ramp, not black | normal |
| 1 | haze: mid-grey band AND low edge energy | pneumonia |
| 2 | rib contrast: 3×3 mean of all four gradient channels, thresholded | normal |
| 3 | brightness with black pixels filled in as 0.6 | pneumonia if high in lung zone |
| 4 | bright fraction (m above 0.60–0.72) | pneumonia if in lateral/lower zones |
| 5 | black fraction | diagnostic only, fc weight 0 |
| 6–9 | the four edge polarities separately, thresholded | normal |
| 10 | fine-detail energy | normal |
| 11 | aerated lung: dark AND ribs nearby (excludes smooth dark background) | normal |
| 12, 13 | coarse brightness step rightwards / leftwards over about 8 px | normal (sharp heart and chest-wall borders) |
| 14, 15 | coarse step downwards (diaphragm) / upwards | normal |
| 16–31 | zero | spare for later passes |

## Final layer

- **Lung-zone map**: rows 1–2 only, with columns 1–2 at weight 1 and columns 0 and 3 at 0.5. The outer columns are down-weighted because they also contain arms and background.
- **Negative weights** (towards normal): dark lung, aerated lung, rib contrast, all edge channels, fine detail, coarse borders.
- **Positive weights** (towards pneumonia): haze, lung-zone brightness, bright fraction in the lateral and lower zones.
- **Exposure reference**: the filled-in brightness of rows 0 and 3 gets a negative weight, so lung brightness is judged partly relative to the rest of the film.
- **Border artefacts**: each coarse-step channel is given zero weight in the cells where zero padding or a bar edge would create a false response. The diaphragm channel is used only in rows 2–3, where the bottom bar has the opposite polarity.
- **Bias**: I estimated the summed evidence for a typical normal at about −12 and a typical hazy pneumonia at about +0.5, in raw units. I put the threshold slightly on the normal side of the midpoint (+6.5), because some pneumonias look crisp. Everything is then scaled by 0.3 so the probabilities do not saturate and the practice table stays readable.

## Expected AUROC

About 0.85 on held-out films from the same hospital and about 0.75 on the other hospital. I expect accuracy at P = 0.5 to be poorly calibrated on this first pass.

```python
# weights_examples_practice_v1.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    fw[3, 0] = -0.8                               # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = -0.8                               # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 6.5])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_01.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.3000  max +0.6000  mean -0.0104
  fc.bias        (1,)             min +1.9500  max +1.9500  mean +1.9500
PRACTICE PASS 1/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8727 | accuracy 0.7891 | sensitivity 0.7853 | specificity 0.8000
mean P(pneumonia): pneumonia images 0.6879, normal images 0.3208
practice_image_id,label,p_pneumonia
P03118,1,0.6788
P03891,1,0.6311
P02974,1,0.3484
P00698,0,0.6304
P01548,0,0.7472
P03352,1,0.6914
P05696,1,0.6355
P02353,1,0.1208
P01763,0,0.2429
P02163,1,0.7551
P00775,0,0.2824
P02179,1,0.7533
P05811,0,0.3560
P04437,1,0.4284
P01654,0,0.2395
P02053,1,0.7805
P03514,1,0.8100
P03434,1,0.9517
P01287,0,0.4381
P03126,1,0.5669
P01915,0,0.3427
P05775,1,0.4208
P05570,1,0.7616
P05057,1,0.4586
P00760,0,0.2537
P04940,1,0.7433
P04256,1,0.5126
P04906,1,0.5921
P03664,1,0.7223
P04954,1,0.2822
P04078,1,0.9634
P05269,1,0.7590
P00952,0,0.0602
P05809,0,0.6524
P04939,1,0.5352
P04495,1,0.7990
P05821,1,0.9317
P01172,0,0.2275
P03015,1,0.7579
P00821,0,0.1483
P01401,0,0.3884
P03024,1,0.7969
P05105,1,0.7406
P01118,0,0.2160
P03846,1,0.7821
P00665,0,0.0992
P05240,1,0.9814
P02183,1,0.9491
P03027,1,0.8414
P01570,0,0.8479
P02533,1,0.5646
P04609,1,0.8575
P04970,1,0.7591
P03860,1,0.2748
P04499,1,0.9179
P03304,1,0.8882
P02531,1,0.2569
P04468,1,0.3790
P02397,1,0.7415
P01128,0,0.2902
P00628,0,0.0836
P02682,1,0.6475
P03858,1,0.5578
P03894,1,0.8052
P05130,1,0.7257
P02273,1,0.8848
P03242,1,0.6860
P04835,1,0.8952
P04814,1,0.7355
P04432,1,0.8170
P03028,1,0.9513
P05226,1,0.9442
P05127,1,0.4916
P04079,1,0.9688
P04955,1,0.3195
P02180,1,0.3544
P04501,1,0.6208
P02504,1,0.6751
P02300,1,0.7113
P04836,1,0.0895
P02743,1,0.6088
P03244,1,0.5030
P04126,1,0.4767
P04443,1,0.4449
P05516,1,0.4112
P03025,1,0.8918
P01360,0,0.1051
P03317,1,0.5009
P02339,1,0.8191
P02973,1,0.7583
P04947,1,0.3211
P00729,0,0.2456
P01931,0,0.4174
P03355,1,0.6900
P04447,1,0.8772
P02554,1,0.9208
P04451,1,0.0935
P03036,1,0.7095
P00862,0,0.0912
P02408,1,0.7105
P05672,1,0.8879
P05738,1,0.9184
P05369,1,0.9566
P03319,1,0.9113
P00816,0,0.2519
P01533,0,0.6469
P01735,0,0.1796
P03639,1,0.8908
P05586,1,0.9419
P00679,0,0.2609
P04490,1,0.8862
P01047,0,0.6141
P02052,1,0.3384
P03026,1,0.7449
P02191,1,0.9823
P05208,1,0.9701
P02797,1,0.8195
P03782,1,0.6112
P00638,0,0.1090
P05808,0,0.8408
P04904,1,0.5762
P02152,1,0.9316
P01972,1,0.8630
P03839,1,0.7319
P03632,1,0.9453
P04483,1,0.5230
P02362,1,0.6110
P02368,1,0.8396
P05807,1,0.9071
P03072,1,0.2686
P03181,1,0.3766
P02272,1,0.9221
P05358,1,0.8680
P01963,1,0.8671
P02207,1,0.6849
P04467,1,0.7047
P02911,1,0.8224
P01109,0,0.1645
P00861,0,0.4626
P03354,1,0.5308
P02033,1,0.2724
P01381,0,0.0212
P00802,0,0.1712
P03294,1,0.8821
P00858,0,0.3086
P04936,1,0.9315
P02777,1,0.8770
P02555,1,0.8950
P02185,1,0.7487
P02080,1,0.4607
P01678,0,0.5894
P01119,0,0.3673
P01032,0,0.2942
P04867,1,0.7782
P00866,0,0.1836
P03929,1,0.3439
P04602,1,0.8096
P03392,1,0.7986
P04128,1,0.5528
P04438,1,0.8692
P05806,1,0.8051
P03269,1,0.6505
P05654,1,0.7005
P05161,1,0.7707
P01388,0,0.1538
P00687,0,0.5126
P01658,0,0.2014
P04907,1,0.9258
P02383,1,0.3717
P02630,1,0.2455
P02752,1,0.7810
P03017,1,0.8723
P01252,0,0.3433
P04309,1,0.2454
P04909,1,0.9074
P01801,0,0.3715
P05408,1,0.9168
P05318,1,0.2909
P03263,1,0.7660
P04260,1,0.6997
P02912,1,0.9501
P04638,1,0.2638
P04158,1,0.4870
P00728,0,0.2234
P04989,1,0.6980
P04449,1,0.6691
P04258,1,0.4274
P03014,1,0.8150
P02681,1,0.8391
P05422,1,0.3709
P02359,1,0.9167
P01707,0,0.5002
P01856,0,0.0212
P05773,1,0.9249
P01978,1,0.9357
P00855,0,0.5902
P04621,1,0.7905
P01023,0,0.1661
P01126,0,0.4911
P03013,1,0.8866
P03533,1,0.8597
P04969,1,0.6210
P01513,0,0.1631
P01950,0,0.7261
P05442,1,0.3411
P05026,1,0.8569
P01444,0,0.1528
P02184,1,0.8427
P03182,1,0.7564
P05375,1,0.7517
P01543,0,0.4085
P02503,1,0.0769
P00746,0,0.4689
P04905,1,0.7221
P04496,1,0.6158
P00797,0,0.1070
P04068,1,0.8258
P01662,0,0.1970
P02776,1,0.6484
P01122,0,0.4212
P03122,1,0.4929
P02392,1,0.3319
P05745,1,0.4019
P01314,0,0.0623
P02270,1,0.7779
P03349,1,0.7724
P01274,0,0.1668
P03034,1,0.9634
P02454,1,0.0679
P01235,0,0.5854
P05460,1,0.5581
P05121,1,0.9593
P04431,1,0.2750
P05569,1,0.7408
P02954,1,0.7301
P03116,1,0.9231
P05794,1,0.8915
P02396,1,0.7452
P02034,1,0.8938
P02763,1,0.6179
P01686,0,0.1254
P04081,1,0.3408
P01862,0,0.2297
P02953,1,0.9386
P05374,1,0.9208
P00791,0,0.3707
P04440,1,0.1711
P03413,1,0.8105
P05818,1,0.8673
P03083,1,0.7013
P04067,1,0.6495
P04990,1,0.7313
P01635,0,0.2209
P03634,1,0.8920
P03198,1,0.8325
P03303,1,0.7437

## FABLE52 (turn 1)

**PRACTICE PASS 2**

This file is identical to pass 1 on purpose; only the file name and header comment differ. Pass 1 scored AUROC 0.873 on its 256 images, but each pass uses different images, so I cannot yet tell a real improvement from batch-to-batch variation.

**Why I am re-running the same weights**

- With roughly 65 normals per batch, AUROC varies by about ±0.03 between batches from sampling alone. A change tested on batch 2 cannot be compared against a baseline measured on batch 1.
- The 782 images cycle, so passes 1, 4, 7, … see nearly the same images (242 of 256 shared), as do passes 2, 5, 8, … and passes 3, 6, 9, ….
- I will therefore spend passes 2 and 3 measuring the unchanged network on the other two batches. From pass 4 onward, each designed change is compared with the baseline on the same children.

**What pass 1 showed**

- Sensitivity (0.785) and specificity (0.80) are balanced, so the hand-set bias is about right and I am leaving it.
- The misses fall into two groups. Six pneumonias scored below 0.2, and I expect these are the crisp, dark-lunged kind like examples 07 and 09. Four normals scored above 0.7, and I expect these are soft, grey infant films like examples 12 and 13.

**Changes I plan to test from pass 4, one per pass**

1. Remove the plain "dark" channel from the outer columns, keeping only the "dark with ribs nearby" channel there. On wide films, dark background beside the arms is probably being counted as aerated lung.
2. Shift weight from absolute brightness towards the edge and contrast channels, which should hold up better at a different hospital with different exposure.
3. Revisit the sign of the fine-detail channel. Interstitial markings in viral pneumonia may raise fine detail in the lungs rather than lower it.

```python
# weights_examples_practice_v2.py
# Identical weights to v1: baseline measurement on the second practice batch.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    fw[3, 0] = -0.8                               # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = -0.8                               # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 6.5])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_02.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.3000  max +0.6000  mean -0.0104
  fc.bias        (1,)             min +1.9500  max +1.9500  mean +1.9500
PRACTICE PASS 2/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8792 | accuracy 0.7930 | sensitivity 0.7795 | specificity 0.8361
mean P(pneumonia): pneumonia images 0.6730, normal images 0.2925
practice_image_id,label,p_pneumonia
P02896,1,0.6703
P01036,0,0.3783
P02571,1,0.2025
P03637,1,0.7127
P01677,0,0.0812
P03859,1,0.3291
P02569,1,0.8975
P04159,1,0.8057
P02584,1,0.9189
P04290,1,0.8875
P03270,1,0.8298
P02873,1,0.6424
P04072,1,0.4558
P02132,1,0.7497
P05469,1,0.2608
P05028,1,0.9006
P03893,1,0.3769
P05587,1,0.3120
P04607,1,0.5983
P05241,1,0.8648
P00701,0,0.4759
P02267,1,0.8306
P02583,1,0.4771
P00661,0,0.0769
P02888,1,0.4963
P02987,1,0.8813
P01294,0,0.5159
P05793,1,0.8718
P03336,1,0.7635
P05239,1,0.9115
P01211,0,0.0525
P03730,1,0.6473
P03322,1,0.6633
P04339,1,0.6536
P02073,1,0.8624
P04452,1,0.8747
P02679,1,0.8042
P01984,1,0.1383
P03271,1,0.7178
P01883,0,0.1608
P04120,1,0.5054
P05126,1,0.8016
P01922,0,0.1922
P04088,1,0.1069
P01474,0,0.1325
P02169,1,0.8783
P01736,0,0.2040
P01783,0,0.5521
P05717,1,0.9108
P04637,1,0.9151
P01997,1,0.0494
P05106,1,0.8133
P01250,0,0.0744
P05125,1,0.8285
P02952,1,0.8507
P03665,1,0.7572
P01206,0,0.1950
P03725,1,0.8181
P01794,0,0.1404
P00620,0,0.4608
P00856,0,0.3135
P01728,0,0.3266
P04868,1,0.6937
P05517,1,0.5327
P01304,0,0.0954
P01479,0,0.2520
P04778,1,0.8752
P02081,1,0.8945
P03845,1,0.7492
P01279,0,0.3254
P04338,1,0.6009
P01313,0,0.3708
P02038,1,0.7725
P04105,1,0.8801
P03320,1,0.9002
P02268,1,0.9534
P04073,1,0.8345
P03438,1,0.8877
P01404,0,0.5473
P03840,1,0.9212
P05616,1,0.5511
P03372,1,0.8823
P05805,1,0.8651
P02095,1,0.9023
P00753,0,0.2393
P04066,1,0.0661
P03857,1,0.7961
P04341,1,0.4828
P03223,1,0.5178
P00639,0,0.3517
P01483,0,0.4154
P02784,1,0.8402
P04082,1,0.4858
P01821,0,0.2945
P04505,1,0.5549
P02556,1,0.5003
P05029,1,0.9276
P04834,1,0.6667
P04816,1,0.3884
P05304,1,0.8173
P02100,1,0.9430
P04952,1,0.4763
P02842,1,0.5022
P05494,1,0.5939
P02874,1,0.8104
P05737,1,0.8513
P04606,1,0.6717
P04257,1,0.7190
P05634,1,0.8665
P01028,0,0.2039
P04209,1,0.7607
P04815,1,0.4502
P03022,1,0.8588
P03295,1,0.9098
P04497,1,0.8863
P01342,0,0.2130
P03849,1,0.4349
P05209,1,0.9267
P00745,0,0.1398
P01035,0,0.4125
P02561,1,0.6417
P01422,0,0.1097
P02364,1,0.1237
P04938,1,0.5530
P05242,1,0.8825
P03316,1,0.8640
P05548,1,0.6542
P02913,1,0.7805
P03121,1,0.5681
P05030,1,0.9279
P01502,0,0.4071
P01300,0,0.0865
P00663,0,0.6129
P02916,1,0.9078
P05412,1,0.9506
P02645,1,0.8921
P04991,1,0.7545
P04311,1,0.0888
P01819,0,0.0916
P04259,1,0.6596
P02988,1,0.0797
P03856,1,0.5425
P01611,0,0.1587
P00946,0,0.3319
P00770,0,0.1603
P05612,1,0.7564
P05243,1,0.9467
P01258,0,0.1802
P04127,1,0.7019
P04968,1,0.8710
P05585,1,0.0134
P02181,1,0.7216
P05160,1,0.5486
P00954,0,0.5066
P03245,1,0.4592
P01013,0,0.4396
P04125,1,0.6771
P02369,1,0.2979
P03638,1,0.6297
P02384,1,0.2331
P05518,1,0.8871
P03848,1,0.1048
P02026,1,0.7218
P03196,1,0.7380
P04070,1,0.4166
P03779,1,0.1427
P01690,0,0.0578
P00803,0,0.1902
P04064,1,0.6792
P05128,1,0.8051
P04951,1,0.4104
P02570,1,0.4382
P04157,1,0.9402
P04279,1,0.8729
P05059,1,0.2919
P01681,0,0.1242
P01403,0,0.3749
P01615,0,0.0531
P02898,1,0.6548
P01010,0,0.6956
P04953,1,0.6974
P02619,1,0.3157
P05554,1,0.8482
P04779,1,0.4189
P02917,1,0.1565
P03669,1,0.9648
P03636,1,0.9181
P02680,1,0.8549
P03371,1,0.8990
P04069,1,0.8136
P03728,1,0.7454
P01660,0,0.2347
P00863,0,0.2484
P04435,1,0.5193
P05245,1,0.8306
P04210,1,0.5951
P03023,1,0.7967
P03847,1,0.6593
P05583,1,0.4054
P02074,1,0.7506
P04207,1,0.7581
P02644,1,0.8130
P01117,0,0.4303
P02512,1,0.7519
P04448,1,0.3855
P02965,1,0.2960
P04233,1,0.7043
P00648,0,0.7492
P05819,1,0.5211
P03453,1,0.8840
P03726,1,0.6868
P04608,1,0.4293
P04280,1,0.6945
P05210,1,0.6254
P00654,0,0.5296
P01522,0,0.0832
P04445,1,0.9184
P03663,1,0.9161
P01490,0,0.6377
P05207,1,0.2696
P03114,1,0.7886
P05251,1,0.8495
P00747,0,0.4435
P05356,1,0.8705
P03729,1,0.3606
P02494,1,0.9669
P02532,1,0.8595
P03781,1,0.8652
P02407,1,0.9592
P03370,1,0.6602
P05635,1,0.7033
P02509,1,0.2455
P03350,1,0.9186
P02076,1,0.7011
P05810,0,0.7313
P02778,1,0.7580
P03458,1,0.9091
P03068,1,0.7383
P01396,0,0.0419
P01145,0,0.3646
P05774,1,0.7398
P00695,0,0.4131
P04080,1,0.1796
P03662,1,0.7955
P05718,1,0.7643
P05642,1,0.7232
P01675,0,0.0952
P05740,1,0.2987
P02182,1,0.7564
P03115,1,0.6847
P04160,1,0.8548
P04387,1,0.6527
P03495,1,0.8313
P04430,1,0.6580
P04489,1,0.8266
P01928,0,0.0661

## FABLE52 (turn 2)

**PRACTICE PASS 3**

This file is again identical to passes 1 and 2 (only the name and header comment differ), so that I have a baseline on the third batch before changing anything.

**Baseline so far, same weights**

| Batch | AUROC | Sensitivity | Specificity |
|---|---|---|---|
| 1 | 0.873 | 0.785 | 0.800 |
| 2 | 0.879 | 0.780 | 0.836 |

The two batches agree closely, so the design is stable at about 0.875 and the bias is reasonably placed. Pass 2 shows the same two failure groups as pass 1: a handful of pneumonias scored below 0.15, and a few normals scored above 0.6.

From pass 4 onward the images largely repeat (pass 4 shares 242 of 256 with pass 1), so each designed change can be compared with the baseline on the same children. The first change I will test is removing the plain "dark" channel from the outer columns.

```python
# weights_examples_practice_v3.py
# Identical weights to v1/v2: baseline measurement on the third practice batch.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    fw[3, 0] = -0.8                               # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = -0.8                               # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 6.5])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_03.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.3000  max +0.6000  mean -0.0104
  fc.bias        (1,)             min +1.9500  max +1.9500  mean +1.9500
PRACTICE PASS 3/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8432 | accuracy 0.7734 | sensitivity 0.8022 | specificity 0.7027
mean P(pneumonia): pneumonia images 0.6860, normal images 0.3513
practice_image_id,label,p_pneumonia
P01903,0,0.0196
P01685,0,0.0848
P01303,0,0.1379
P00718,0,0.5626
P04427,1,0.2355
P02816,1,0.6974
P03855,1,0.5248
P04071,1,0.8116
P05166,1,0.7848
P03272,1,0.7823
P04488,1,0.9061
P01236,0,0.2994
P03393,1,0.9241
P01170,0,0.1001
P05056,1,0.7850
P05224,1,0.8986
P03318,1,0.9192
P04446,1,0.5907
P04444,1,0.6939
P05380,1,0.9153
P02781,1,0.9158
P03016,1,0.6912
P01059,0,0.0840
P04123,1,0.1131
P04091,1,0.7976
P02914,1,0.9029
P02079,1,0.5867
P05525,1,0.5433
P01550,0,0.3237
P02550,1,0.7095
P00768,0,0.1033
P01373,0,0.3475
P04090,1,0.9103
P04910,1,0.6767
P05725,1,0.8053
P01769,0,0.0406
P01692,0,0.1851
P02955,1,0.8347
P03086,1,0.8581
P04502,1,0.9219
P05167,1,0.2343
P05107,1,0.8284
P05804,1,0.7191
P01867,0,0.6049
P01498,0,0.1516
P03631,1,0.8661
P05032,1,0.6176
P02358,1,0.8025
P05225,1,0.8574
P02551,1,0.7368
P05580,1,0.9006
P05058,1,0.8742
P02164,1,0.1201
P00789,0,0.0821
P01198,0,0.7798
P00854,0,0.6608
P02915,1,0.8507
P01021,0,0.1623
P05641,1,0.8411
P01962,1,0.7353
P03373,1,0.8546
P04491,1,0.7785
P03222,1,0.7346
P02558,1,0.5088
P01111,0,0.7093
P03199,1,0.7331
P04340,1,0.4085
P04482,1,0.6628
P04310,1,0.7804
P05120,1,0.8565
P05027,1,0.8113
P05653,1,0.3507
P02068,1,0.6254
P04292,1,0.8977
P04988,1,0.8249
P03351,1,0.8761
P01508,0,0.8310
P02037,1,0.8328
P05252,1,0.9247
P05031,1,0.2601
P05159,1,0.5381
P05421,1,0.8893
P02178,1,0.6553
P01046,0,0.3157
P00749,0,0.2041
P03117,1,0.5473
P02067,1,0.9194
P01461,0,0.5147
P02972,1,0.9605
P01334,0,0.3334
P01689,0,0.4775
P01998,1,0.7667
P03454,1,0.5134
P04426,1,0.1281
P02476,1,0.8346
P05060,1,0.3204
P04500,1,0.9163
P04869,1,0.7531
P04208,1,0.3277
P02548,1,0.3818
P03780,1,0.2588
P02796,1,0.7128
P01399,0,0.1783
P04089,1,0.8486
P02131,1,0.1509
P04504,1,0.8666
P03542,1,0.7214
P01382,0,0.7319
P03727,1,0.7215
P00751,0,0.4336
P01326,0,0.1492
P01566,0,0.2158
P01603,0,0.0630
P04232,1,0.9152
P04837,1,0.8573
P03670,1,0.9429
P04603,1,0.8128
P01512,0,0.1879
P02365,1,0.2057
P02782,1,0.6916
P05270,1,0.7348
P02271,1,0.9236
P03635,1,0.5717
P03305,1,0.8930
P04623,1,0.5659
P00734,0,0.2482
P02798,1,0.8330
P02557,1,0.1923
P02398,1,0.4266
P02101,1,0.8095
P01238,0,0.0682
P04124,1,0.7882
P04946,1,0.4475
P02508,1,0.9701
P02540,1,0.8951
P04498,1,0.7383
P05537,1,0.9214
P03534,1,0.6196
P01817,0,0.2235
P03048,1,0.6249
P05823,1,0.5504
P05739,1,0.9499
P02477,1,0.3198
P05555,1,0.5970
P01804,0,0.2288
P00776,0,0.5974
P01141,0,0.2366
P02631,1,0.4372
P00684,0,0.0189
P00853,0,0.6837
P01176,0,0.1189
P00798,0,0.6472
P01005,0,0.6924
P00840,0,0.3587
P03315,1,0.9656
P04436,1,0.8253
P02027,1,0.6646
P01564,0,0.6850
P04503,1,0.9624
P01402,0,0.3697
P04450,1,0.8665
P01254,0,0.5126
P03087,1,0.8896
P01467,0,0.7934
P00748,0,0.1813
P05165,1,0.1806
P04429,1,0.7596
P03047,1,0.6817
P04119,1,0.3107
P03120,1,0.6039
P01971,1,0.8783
P03035,1,0.4639
P04428,1,0.7140
P04639,1,0.5846
P03129,1,0.7466
P02553,1,0.7638
P02360,1,0.7281
P04622,1,0.3545
P01941,0,0.8093
P01243,0,0.0980
P05673,1,0.8643
P05584,1,0.7238
P01698,0,0.2669
P04487,1,0.7322
P02620,1,0.6033
P04434,1,0.8782
P03069,1,0.5393
P02124,1,0.9473
P05055,1,0.6940
P01542,0,0.0865
P01800,0,0.3233
P01471,0,0.4391
P05615,1,0.8921
P00857,0,0.2442
P02783,1,0.7344
P01973,1,0.7121
P01171,0,0.1756
P04937,1,0.9132
P04439,1,0.4266
P04777,1,0.8882
P03243,1,0.3180
P01218,0,0.1219
P01150,0,0.2297
P03374,1,0.8959
P01390,0,0.3509
P02552,1,0.8028
P00977,0,0.6407
P02779,1,0.3732
P02361,1,0.0814
P05590,1,0.8857
P03516,1,0.9450
P00852,0,0.2859
P04833,1,0.7226
P03180,1,0.8160
P02897,1,0.0669
P02455,1,0.5604
P03892,1,0.7158
P04388,1,0.9045
P00874,0,0.1949
P05558,1,0.7274
P01454,0,0.7038
P00761,0,0.6943
P01805,0,0.1948
P03668,1,0.3301
P04104,1,0.8578
P05129,1,0.7615
P01586,0,0.1055
P02208,1,0.1330
P05407,1,0.4914
P04336,1,0.5404
P04337,1,0.5971
P04950,1,0.6873
P05244,1,0.9687
P02391,1,0.9421
P02549,1,0.3590
P03353,1,0.9072
P01558,0,0.6295
P05054,1,0.8671
P01773,0,0.4686
P01257,0,0.6121
P03633,1,0.7655
P03383,1,0.8908
P05368,1,0.3901
P01379,0,0.3682
P01110,0,0.1300
P04289,1,0.4344
P05155,1,0.7227
P05776,1,0.4382
P01743,0,0.5843
P01190,0,0.4991
P04389,1,0.8337
P03861,1,0.9076
P05338,1,0.6102
P02740,1,0.6380
P03241,1,0.6826
P04605,1,0.3694

## FABLE52 (turn 3)

**PRACTICE PASS 4**

**Baseline, unchanged weights on all three batches**

| Batch | Pass | AUROC | Sensitivity | Specificity | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| 1 | 1 | 0.873 | 0.785 | 0.800 | 0.688 / 0.321 |
| 2 | 2 | 0.879 | 0.780 | 0.836 | 0.673 / 0.293 |
| 3 | 3 | 0.843 | 0.802 | 0.703 | 0.686 / 0.351 |

The baseline averages about 0.865, and identical weights differ by 0.036 between batches. Batch 3 is the weakest because many of its normals score above 0.6, so false positives on normals are the main weakness there.

**How I will test changes from here**

Pass 4 shares 242 of its 256 images with pass 1, pass 5 lines up with pass 2, and pass 6 with pass 3. I will test one designed change per pass against the baseline on the matching batch. I keep a change only if AUROC on that batch rises by at least about 0.005, and then I re-check the kept changes together on all three batches.

**The one change in this pass (change A)**

- **What:** the plain "dark, not black" channel (conv2 channel 0) gets zero weight in the outer columns 0 and 3. It previously had −0.5 there.
- **Why:** in the wide example films (01, 03, 06, 10), the areas beside the chest and arms in rows 1–2 are dark grey background at about 0.1–0.2. That is not black enough for the black detector to mask, so channel 0 counts it as aerated lung and pushes those films towards normal. All four of those films are pneumonia, and this may explain some of the pneumonias scoring below 0.2.
- **What stays:** the "dark with ribs nearby" channel (11) keeps its weight in the outer columns. Smooth background has no ribs, so real lateral lung is still credited.
- **Bias:** I estimate the removed term averaged about −0.6 raw (4 cells × 0.5 × roughly 0.3 mean activation). I lower the raw bias from 6.5 to 5.9 so the operating point stays put. This does not affect AUROC.

Everything else is identical to passes 1–3.

```python
# weights_examples_practice_v4.py
# Change A vs v1-v3: plain "dark" channel (conv2 ch 0) no longer weighted in outer columns;
# raw bias 6.5 -> 5.9 to compensate for the removed negative evidence.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]
    Lin = np.zeros((4, 4))                        # inner columns only (change A)
    Lin[1] = [0.0, 1.0, 1.0, 0.0]
    Lin[2] = [0.0, 1.0, 1.0, 0.0]

    fw[0] = -1.0 * Lin                            # dark lung -> normal (inner columns only)
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    fw[3, 0] = -0.8                               # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = -0.8                               # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 5.9])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_04.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.3000  max +0.6000  mean -0.0093
  fc.bias        (1,)             min +1.7700  max +1.7700  mean +1.7700
PRACTICE PASS 4/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8718 | accuracy 0.7891 | sensitivity 0.7958 | specificity 0.7692
mean P(pneumonia): pneumonia images 0.6976, normal images 0.3371
practice_image_id,label,p_pneumonia
P03783,1,0.3839
P01107,0,0.4778
P04604,1,0.6180
P05699,1,0.3102
P02496,1,0.1568
P05502,1,0.8613
P00678,0,0.1795
P03021,1,0.6024
P05357,1,0.5897
P05746,1,0.9364
P01914,0,0.5831
P04908,1,0.7734
P04433,1,0.9088
P05168,1,0.7645
P03118,1,0.6692
P03891,1,0.6749
P02974,1,0.3569
P00698,0,0.6393
P01548,0,0.7474
P03352,1,0.7012
P05696,1,0.6266
P02353,1,0.1291
P01763,0,0.2486
P02163,1,0.7519
P00775,0,0.2965
P02179,1,0.7445
P05811,0,0.3764
P04437,1,0.4855
P01654,0,0.2587
P02053,1,0.7967
P03514,1,0.7999
P03434,1,0.9574
P01287,0,0.4503
P03126,1,0.5606
P01915,0,0.3624
P05775,1,0.4459
P05570,1,0.7820
P05057,1,0.4825
P00760,0,0.2697
P04940,1,0.7423
P04256,1,0.5421
P04906,1,0.6640
P03664,1,0.7718
P04954,1,0.3431
P04078,1,0.9603
P05269,1,0.8051
P00952,0,0.0655
P05809,0,0.6517
P04939,1,0.6126
P04495,1,0.8386
P05821,1,0.9324
P01172,0,0.2340
P03015,1,0.7764
P00821,0,0.1509
P01401,0,0.3973
P03024,1,0.7929
P05105,1,0.7541
P01118,0,0.2177
P03846,1,0.8076
P00665,0,0.1016
P05240,1,0.9832
P02183,1,0.9585
P03027,1,0.8647
P01570,0,0.8300
P02533,1,0.5565
P04609,1,0.8415
P04970,1,0.7975
P03860,1,0.2863
P04499,1,0.9241
P03304,1,0.8831
P02531,1,0.2817
P04468,1,0.4774
P02397,1,0.7755
P01128,0,0.3190
P00628,0,0.0889
P02682,1,0.6706
P03858,1,0.5698
P03894,1,0.8063
P05130,1,0.7206
P02273,1,0.8959
P03242,1,0.7046
P04835,1,0.8920
P04814,1,0.7806
P04432,1,0.8182
P03028,1,0.9518
P05226,1,0.9498
P05127,1,0.5683
P04079,1,0.9676
P04955,1,0.3391
P02180,1,0.3880
P04501,1,0.6993
P02504,1,0.6709
P02300,1,0.7150
P04836,1,0.0985
P02743,1,0.6126
P03244,1,0.5381
P04126,1,0.5637
P04443,1,0.4758
P05516,1,0.4651
P03025,1,0.8819
P01360,0,0.1125
P03317,1,0.5754
P02339,1,0.8162
P02973,1,0.7924
P04947,1,0.3592
P00729,0,0.2591
P01931,0,0.4281
P03355,1,0.6929
P04447,1,0.8979
P02554,1,0.9221
P04451,1,0.1346
P03036,1,0.7034
P00862,0,0.1006
P02408,1,0.6944
P05672,1,0.8858
P05738,1,0.9120
P05369,1,0.9611
P03319,1,0.9071
P00816,0,0.2637
P01533,0,0.6493
P01735,0,0.1859
P03639,1,0.8899
P05586,1,0.9528
P00679,0,0.2751
P04490,1,0.8875
P01047,0,0.6161
P02052,1,0.3494
P03026,1,0.7423
P02191,1,0.9814
P05208,1,0.9688
P02797,1,0.8051
P03782,1,0.6653
P00638,0,0.1144
P05808,0,0.8289
P04904,1,0.6458
P02152,1,0.9330
P01972,1,0.8665
P03839,1,0.7860
P03632,1,0.9495
P04483,1,0.5979
P02362,1,0.6268
P02368,1,0.8439
P05807,1,0.9191
P03072,1,0.2949
P03181,1,0.3689
P02272,1,0.9283
P05358,1,0.8581
P01963,1,0.8659
P02207,1,0.6950
P04467,1,0.7185
P02911,1,0.8152
P01109,0,0.1781
P00861,0,0.4656
P03354,1,0.5915
P02033,1,0.3489
P01381,0,0.0246
P00802,0,0.1685
P03294,1,0.8817
P00858,0,0.3167
P04936,1,0.9282
P02777,1,0.8681
P02555,1,0.9078
P02185,1,0.7956
P02080,1,0.5375
P01678,0,0.6065
P01119,0,0.3846
P01032,0,0.3107
P04867,1,0.7936
P00866,0,0.1934
P03929,1,0.3412
P04602,1,0.8185
P03392,1,0.8301
P04128,1,0.5484
P04438,1,0.8751
P05806,1,0.8116
P03269,1,0.6880
P05654,1,0.6800
P05161,1,0.7646
P01388,0,0.1714
P00687,0,0.5276
P01658,0,0.2227
P04907,1,0.9258
P02383,1,0.4300
P02630,1,0.2621
P02752,1,0.7807
P03017,1,0.8838
P01252,0,0.3540
P04309,1,0.3175
P04909,1,0.9098
P01801,0,0.3923
P05408,1,0.9257
P05318,1,0.3222
P03263,1,0.7562
P04260,1,0.7348
P02912,1,0.9569
P04638,1,0.2958
P04158,1,0.5851
P00728,0,0.2467
P04989,1,0.7685
P04449,1,0.6507
P04258,1,0.4499
P03014,1,0.8343
P02681,1,0.8465
P05422,1,0.4332
P02359,1,0.9077
P01707,0,0.5036
P01856,0,0.0246
P05773,1,0.9319
P01978,1,0.9446
P00855,0,0.5966
P04621,1,0.8147
P01023,0,0.1750
P01126,0,0.5104
P03013,1,0.8961
P03533,1,0.8604
P04969,1,0.6534
P01513,0,0.1862
P01950,0,0.7585
P05442,1,0.3502
P05026,1,0.8727
P01444,0,0.1691
P02184,1,0.8507
P03182,1,0.7607
P05375,1,0.8167
P01543,0,0.4218
P02503,1,0.0867
P00746,0,0.4788
P04905,1,0.7736
P04496,1,0.6485
P00797,0,0.1222
P04068,1,0.8486
P01662,0,0.2141
P02776,1,0.6437
P01122,0,0.4419
P03122,1,0.4914
P02392,1,0.3383
P05745,1,0.4126
P01314,0,0.0717
P02270,1,0.8033
P03349,1,0.7674
P01274,0,0.1787
P03034,1,0.9601
P02454,1,0.0742
P01235,0,0.5764
P05460,1,0.5902
P05121,1,0.9554
P04431,1,0.2968
P05569,1,0.7570
P02954,1,0.7526
P03116,1,0.9162
P05794,1,0.8813
P02396,1,0.7953
P02034,1,0.8884
P02763,1,0.6197
P01686,0,0.1402
P04081,1,0.4071

## FABLE52 (turn 4)

**PRACTICE PASS 5**

**Result of pass 4 (change A): not kept**

Change A removed the plain "dark" channel from the outer columns. On batch 1 the AUROC went from 0.8727 (pass 1) to 0.8718 (pass 4), which is no improvement.

- The per-image table shows why: almost every score moved up by a similar small amount in both classes, so the ranking barely changed. For example, pneumonia P02353 went from 0.121 to 0.129 and normal P01570 from 0.848 to 0.830.
- The pneumonias that scored below 0.2 are still below 0.2 (P02353, P04836, P02503, P02454, P04451). My guess that dark background beside the arms was causing those misses was wrong.
- Fourteen of the 256 images differ between the two passes, so the comparison is not perfectly paired. Even so, a 0.001 difference is far below my keep threshold of about 0.005.

I have reverted change A. The weights below start again from the pass 1–3 baseline.

**The one change in this pass (change B)**

- **What:** the exposure reference weight on rows 0 and 3 of the filled-in brightness channel (conv2 channel 3) goes from −0.8 to −1.5 per cell.
- **Why:** the lung-zone brightness weights sum to +12, but the reference weights summed to only −6.4. A film that is brighter overall was therefore pushed towards pneumonia just by its exposure. With −1.5 × 8 = −12 the term is balanced: adding a constant to the whole film now leaves it unchanged, and it measures lung brightness relative to the rest of the film.
- **Expected effect on false positives:** the soft grey normal films (examples 12, 13) have a very white chin and abdomen in rows 0 and 3. A stronger reference should pull them back towards normal.
- **Expected cost:** crisp pneumonias with a bright abdomen (example 09) will be pushed slightly further towards normal.
- **Transfer:** a balanced term should also depend less on a different hospital's exposure settings.
- **Bias:** the reference cells average about 0.6, so the extra negative evidence is about 0.7 × 8 × 0.6 ≈ 3.3 raw. I raise the raw bias from 6.5 to 9.8 to hold the operating point. This does not affect AUROC.

This pass runs on batch 2, so I will compare it with pass 2 (AUROC 0.8792, sensitivity 0.780, specificity 0.836).

```python
# weights_examples_practice_v5.py
# Change A (pass 4) reverted. Change B vs baseline v1-v3: exposure reference weight on
# rows 0 and 3 of conv2 ch 3 goes -0.8 -> -1.5 (balances the +12 lung-zone brightness weights);
# raw bias 6.5 -> 9.8 to compensate.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal (change A reverted)
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 9.8])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_05.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0137
  fc.bias        (1,)             min +2.9400  max +2.9400  mean +2.9400
PRACTICE PASS 5/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8854 | accuracy 0.7891 | sensitivity 0.7629 | specificity 0.8710
mean P(pneumonia): pneumonia images 0.6728, normal images 0.2837
practice_image_id,label,p_pneumonia
P01862,0,0.2030
P02953,1,0.9364
P05374,1,0.9208
P00791,0,0.3618
P04440,1,0.1684
P03413,1,0.8077
P05818,1,0.8604
P03083,1,0.6611
P04067,1,0.6533
P04990,1,0.7363
P01635,0,0.2061
P03634,1,0.8936
P03198,1,0.8293
P03303,1,0.7290
P02896,1,0.6654
P01036,0,0.3592
P02571,1,0.1916
P03637,1,0.7072
P01677,0,0.0765
P03859,1,0.3289
P02569,1,0.8959
P04159,1,0.8054
P02584,1,0.9143
P04290,1,0.8943
P03270,1,0.8256
P02873,1,0.6412
P04072,1,0.4606
P02132,1,0.7451
P05469,1,0.2522
P05028,1,0.9004
P03893,1,0.3632
P05587,1,0.3105
P04607,1,0.6005
P05241,1,0.8608
P00701,0,0.4620
P02267,1,0.8352
P02583,1,0.4642
P00661,0,0.0751
P02888,1,0.4885
P02987,1,0.8795
P01294,0,0.5011
P05793,1,0.8888
P03336,1,0.7522
P05239,1,0.9118
P01211,0,0.0490
P03730,1,0.6432
P03322,1,0.6498
P04339,1,0.6637
P02073,1,0.8616
P04452,1,0.8742
P02679,1,0.7951
P01984,1,0.1409
P03271,1,0.7142
P01883,0,0.1411
P04120,1,0.4794
P05126,1,0.7968
P01922,0,0.1904
P04088,1,0.1027
P01474,0,0.1217
P02169,1,0.8710
P01736,0,0.1855
P01783,0,0.5329
P05717,1,0.9128
P04637,1,0.9189
P01997,1,0.0507
P05106,1,0.8036
P01250,0,0.0743
P05125,1,0.8281
P02952,1,0.8425
P03665,1,0.7500
P01206,0,0.1868
P03725,1,0.8267
P01794,0,0.1181
P00620,0,0.4365
P00856,0,0.2880
P01728,0,0.2921
P04868,1,0.6748
P05517,1,0.5282
P01304,0,0.0901
P01479,0,0.2463
P04778,1,0.8675
P02081,1,0.8936
P03845,1,0.7655
P01279,0,0.3085
P04338,1,0.6022
P01313,0,0.3699
P02038,1,0.7519
P04105,1,0.8762
P03320,1,0.9000
P02268,1,0.9535
P04073,1,0.8204
P03438,1,0.8842
P01404,0,0.5385
P03840,1,0.9300
P05616,1,0.5225
P03372,1,0.8804
P05805,1,0.8621
P02095,1,0.9038
P00753,0,0.2242
P04066,1,0.0681
P03857,1,0.7968
P04341,1,0.4578
P03223,1,0.4873
P00639,0,0.3498
P01483,0,0.4070
P02784,1,0.8352
P04082,1,0.4741
P01821,0,0.2827
P04505,1,0.5466
P02556,1,0.4958
P05029,1,0.9245
P04834,1,0.6741
P04816,1,0.3756
P05304,1,0.8317
P02100,1,0.9477
P04952,1,0.4698
P02842,1,0.4811
P05494,1,0.6122
P02874,1,0.8031
P05737,1,0.8426
P04606,1,0.6943
P04257,1,0.7003
P05634,1,0.8577
P01028,0,0.1896
P04209,1,0.7537
P04815,1,0.4703
P03022,1,0.8433
P03295,1,0.9053
P04497,1,0.8795
P01342,0,0.1971
P03849,1,0.4058
P05209,1,0.9266
P00745,0,0.1323
P01035,0,0.3940
P02561,1,0.6206
P01422,0,0.0956
P02364,1,0.1201
P04938,1,0.5547
P05242,1,0.8825
P03316,1,0.8612
P05548,1,0.6411
P02913,1,0.7711
P03121,1,0.5582
P05030,1,0.9267
P01502,0,0.3948
P01300,0,0.0794
P00663,0,0.6103
P02916,1,0.9075
P05412,1,0.9506
P02645,1,0.8916
P04991,1,0.7532
P04311,1,0.0930
P01819,0,0.0849
P04259,1,0.6272
P02988,1,0.0759
P03856,1,0.5385
P01611,0,0.1430
P00946,0,0.3222
P00770,0,0.1474
P05612,1,0.7494
P05243,1,0.9453
P01258,0,0.1700
P04127,1,0.7069
P04968,1,0.8535
P05585,1,0.0125
P02181,1,0.6949
P05160,1,0.5403
P00954,0,0.4956
P03245,1,0.4594
P01013,0,0.4201
P04125,1,0.6712
P02369,1,0.3031
P03638,1,0.6508
P02384,1,0.2127
P05518,1,0.8871
P03848,1,0.1030
P02026,1,0.7226
P03196,1,0.7139
P04070,1,0.4703
P03779,1,0.1387
P01690,0,0.0543
P00803,0,0.1808
P04064,1,0.6749
P05128,1,0.8121
P04951,1,0.4038
P02570,1,0.4063
P04157,1,0.9331
P04279,1,0.8680
P05059,1,0.2748
P01681,0,0.1056
P01403,0,0.3491
P01615,0,0.0515
P02898,1,0.6439
P01010,0,0.6841
P04953,1,0.6934
P02619,1,0.3085
P05554,1,0.8289
P04779,1,0.4129
P02917,1,0.1536
P03669,1,0.9666
P03636,1,0.9217
P02680,1,0.8447
P03371,1,0.8973
P04069,1,0.8153
P03728,1,0.7463
P01660,0,0.2121
P00863,0,0.2245
P04435,1,0.5426
P05245,1,0.8260
P04210,1,0.5487
P03023,1,0.7927
P03847,1,0.6618
P05583,1,0.4034
P02074,1,0.7397
P04207,1,0.7600
P02644,1,0.8077
P01117,0,0.3780
P02512,1,0.7568
P04448,1,0.4300
P02965,1,0.2794
P04233,1,0.6773
P00648,0,0.7107
P05819,1,0.5083
P03453,1,0.8822
P03726,1,0.6960
P04608,1,0.4204
P04280,1,0.6994
P05210,1,0.5822
P00654,0,0.4983
P01522,0,0.0805
P04445,1,0.9215
P03663,1,0.9163
P01490,0,0.6051
P05207,1,0.2617
P03114,1,0.7401
P05251,1,0.8477
P00747,0,0.4313
P05356,1,0.8695
P03729,1,0.3525
P02494,1,0.9647
P02532,1,0.8692
P03781,1,0.8593
P02407,1,0.9601
P03370,1,0.6382
P05635,1,0.6973
P02509,1,0.2153
P03350,1,0.9169
P02076,1,0.6947
P05810,0,0.6903
P02778,1,0.7378
P03458,1,0.9081
P03068,1,0.7262
P01396,0,0.0374
P01145,0,0.3360
P05774,1,0.7138
P00695,0,0.4039

## FABLE52 (turn 5)

**PRACTICE PASS 6**

This file is identical to pass 5 (change B only); the name and header comment are the only differences. I am re-running it on batch 3 to confirm change B before building on it.

**Result of pass 5 (change B): kept provisionally**

Change B raised the exposure-reference weight on rows 0 and 3 from −0.8 to −1.5. On batch 2:

| | AUROC | Sensitivity | Specificity | Mean P (pneumonia / normal) |
|---|---|---|---|---|
| Pass 2, baseline | 0.8792 | 0.780 | 0.836 | 0.673 / 0.293 |
| Pass 5, change B | 0.8854 | 0.763 | 0.871 | 0.673 / 0.284 |

- **Size of the gain:** +0.006 is only just above my keep threshold of about 0.005. It is much smaller than the 0.036 spread between batches, and 14 of the 256 images differ between the two passes. On AUROC alone this is not convincing.
- **Paired evidence:** the images shared by both passes moved the way the design predicted. High-scoring normals dropped by 0.02–0.05 (P00648 0.749 → 0.711, P05810 0.731 → 0.690, P01117 0.430 → 0.378, P01490 0.638 → 0.605). Pneumonias barely moved (P02569 0.898 → 0.896, P03859 0.329 → 0.329, P04072 0.456 → 0.461).
- **What it did not fix:** the pneumonias scoring below 0.15 are unchanged (P05585, P01997, P04066, P02988).
- **Operating point:** sensitivity fell slightly and specificity rose, so my bias compensation was a little short. This does not affect AUROC, and I will re-centre the bias at the end.

**Why I am confirming on batch 3**

Batch 3 is the weakest batch (AUROC 0.8432, specificity 0.703), and its problem is normals scoring above 0.6. That is the failure change B is meant to reduce. If B is real, it should help here at least as much as on batch 2. If AUROC on batch 3 does not rise, I will treat the pass 5 gain as noise and revert B.

**Next change, to be tested after this**

The "haze" channel's grey band has its plateau at 0.42–0.60, and I weight it most heavily in the two central columns. Those columns also contain the heart, and in infants the wide thymus shadow, which is smooth and of about that brightness. I suspect the haze channel fires on the normal cardiothymic shadow in films like examples 02, 08, 12 and 13. The test will be to lower the band to roughly 0.38–0.50, so it covers veiled lung but not the heart.

```python
# weights_examples_practice_v6.py
# Identical weights to v5 (baseline + change B: exposure reference -1.5 on rows 0 and 3 of
# conv2 ch 3, raw bias 9.8). Confirmation run of change B on the third practice batch.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 9.8])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_06.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0137
  fc.bias        (1,)             min +2.9400  max +2.9400  mean +2.9400
PRACTICE PASS 6/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8557 | accuracy 0.7891 | sensitivity 0.8098 | specificity 0.7361
mean P(pneumonia): pneumonia images 0.6853, normal images 0.3287
practice_image_id,label,p_pneumonia
P04080,1,0.1843
P03662,1,0.8098
P05718,1,0.7618
P05642,1,0.7108
P01675,0,0.0863
P05740,1,0.2850
P02182,1,0.7501
P03115,1,0.6807
P04160,1,0.8410
P04387,1,0.6620
P03495,1,0.8298
P04430,1,0.6592
P04489,1,0.8276
P01928,0,0.0651
P01903,0,0.0181
P01685,0,0.0755
P01303,0,0.1262
P00718,0,0.5421
P04427,1,0.2371
P02816,1,0.6815
P03855,1,0.5202
P04071,1,0.7972
P05166,1,0.7753
P03272,1,0.7809
P04488,1,0.9050
P01236,0,0.3081
P03393,1,0.9217
P01170,0,0.0922
P05056,1,0.7819
P05224,1,0.8965
P03318,1,0.9170
P04446,1,0.6264
P04444,1,0.7139
P05380,1,0.9121
P02781,1,0.9109
P03016,1,0.6950
P01059,0,0.0789
P04123,1,0.1165
P04091,1,0.7833
P02914,1,0.9013
P02079,1,0.5657
P05525,1,0.5359
P01550,0,0.3113
P02550,1,0.6849
P00768,0,0.0979
P01373,0,0.3447
P04090,1,0.9071
P04910,1,0.6564
P05725,1,0.8067
P01769,0,0.0380
P01692,0,0.1669
P02955,1,0.8224
P03086,1,0.8546
P04502,1,0.9194
P05167,1,0.2303
P05107,1,0.8192
P05804,1,0.7148
P01867,0,0.5766
P01498,0,0.1347
P03631,1,0.8651
P05032,1,0.5908
P02358,1,0.8028
P05225,1,0.8573
P02551,1,0.7313
P05580,1,0.9005
P05058,1,0.8771
P02164,1,0.1183
P00789,0,0.0791
P01198,0,0.7803
P00854,0,0.6681
P02915,1,0.8579
P01021,0,0.1428
P05641,1,0.8508
P01962,1,0.7623
P03373,1,0.8522
P04491,1,0.7665
P03222,1,0.7200
P02558,1,0.4852
P01111,0,0.6859
P03199,1,0.7256
P04340,1,0.4193
P04482,1,0.6632
P04310,1,0.7675
P05120,1,0.8535
P05027,1,0.8127
P05653,1,0.3307
P02068,1,0.6096
P04292,1,0.8950
P04988,1,0.8243
P03351,1,0.8737
P01508,0,0.8293
P02037,1,0.8364
P05252,1,0.9252
P05031,1,0.2553
P05159,1,0.5388
P05421,1,0.8886
P02178,1,0.6563
P01046,0,0.2919
P00749,0,0.1920
P03117,1,0.5349
P02067,1,0.9170
P01461,0,0.4755
P02972,1,0.9612
P01334,0,0.3150
P01689,0,0.4491
P01998,1,0.7587
P03454,1,0.5072
P04426,1,0.1246
P02476,1,0.8305
P05060,1,0.3306
P04500,1,0.9118
P04869,1,0.7326
P04208,1,0.3237
P02548,1,0.3585
P03780,1,0.2682
P02796,1,0.6937
P01399,0,0.1667
P04089,1,0.8317
P02131,1,0.1489
P04504,1,0.8571
P03542,1,0.7195
P01382,0,0.7113
P03727,1,0.7199
P00751,0,0.4243
P01326,0,0.1383
P01566,0,0.2089
P01603,0,0.0544
P04232,1,0.9132
P04837,1,0.8551
P03670,1,0.9438
P04603,1,0.8176
P01512,0,0.1812
P02365,1,0.1872
P02782,1,0.6887
P05270,1,0.7413
P02271,1,0.9207
P03635,1,0.6055
P03305,1,0.8933
P04623,1,0.5622
P00734,0,0.2442
P02798,1,0.8105
P02557,1,0.1894
P02398,1,0.4075
P02101,1,0.8065
P01238,0,0.0606
P04124,1,0.7816
P04946,1,0.4375
P02508,1,0.9674
P02540,1,0.8931
P04498,1,0.7317
P05537,1,0.9208
P03534,1,0.6363
P01817,0,0.2127
P03048,1,0.5987
P05823,1,0.5358
P05739,1,0.9492
P02477,1,0.3073
P05555,1,0.5780
P01804,0,0.2122
P00776,0,0.5986
P01141,0,0.2281
P02631,1,0.4509
P00684,0,0.0165
P00853,0,0.6691
P01176,0,0.1095
P00798,0,0.6306
P01005,0,0.6952
P00840,0,0.3299
P03315,1,0.9644
P04436,1,0.8182
P02027,1,0.6573
P01564,0,0.6718
P04503,1,0.9610
P01402,0,0.3555
P04450,1,0.8698
P01254,0,0.4916
P03087,1,0.8898
P01467,0,0.7912
P00748,0,0.1676
P05165,1,0.1754
P04429,1,0.7621
P03047,1,0.6662
P04119,1,0.3331
P03120,1,0.5942
P01971,1,0.8765
P03035,1,0.4084
P04428,1,0.7119
P04639,1,0.5585
P03129,1,0.7417
P02553,1,0.7534
P02360,1,0.7158
P04622,1,0.3495
P01941,0,0.7954
P01243,0,0.0935
P05673,1,0.8589
P05584,1,0.7188
P01698,0,0.2517
P04487,1,0.7321
P02620,1,0.5879
P04434,1,0.8743
P03069,1,0.4853
P02124,1,0.9436
P05055,1,0.7026
P01542,0,0.0817
P01800,0,0.2963
P01471,0,0.3931
P05615,1,0.8867
P00857,0,0.2301
P02783,1,0.7312
P01973,1,0.7004
P01171,0,0.1626
P04937,1,0.9103
P04439,1,0.4448
P04777,1,0.8879
P03243,1,0.3016
P01218,0,0.1095
P01150,0,0.2098
P03374,1,0.8894
P01390,0,0.3603
P02552,1,0.8011
P00977,0,0.6201
P02779,1,0.3640
P02361,1,0.0796
P05590,1,0.8826
P03516,1,0.9401
P00852,0,0.2605
P04833,1,0.7280
P03180,1,0.7988
P02897,1,0.0673
P02455,1,0.5436
P03892,1,0.7123
P04388,1,0.9091
P00874,0,0.1912
P05558,1,0.7203
P01454,0,0.6575
P00761,0,0.6917
P01805,0,0.1787
P03668,1,0.3263
P04104,1,0.8509
P05129,1,0.7641
P01586,0,0.0964
P02208,1,0.1289
P05407,1,0.5204
P04336,1,0.5720
P04337,1,0.6036
P04950,1,0.6949
P05244,1,0.9669
P02391,1,0.9405
P02549,1,0.3327
P03353,1,0.8986
P01558,0,0.6199
P05054,1,0.8725
P01773,0,0.4461
P01257,0,0.5764
P03633,1,0.7628
P03383,1,0.8890

## FABLE52 (turn 6)

**PRACTICE PASS 7**

**Result of pass 6 (change B on batch 3): kept, but the gain is small and partly a composition effect**

| Batch 3 | AUROC | Sensitivity | Specificity | Mean P (pneumonia / normal) |
|---|---|---|---|---|
| Pass 3, baseline | 0.8432 | 0.802 | 0.703 (52/74) | 0.686 / 0.351 |
| Pass 6, change B | 0.8557 | 0.810 | 0.736 (53/72) | 0.685 / 0.329 |

The headline +0.0125 overstates what B did, because 14 of the 256 images differ between the two passes:

- **Composition:** pass 3's dropped images included four normals, two of them mid-to-high scorers (0.584 and 0.499). The images that replaced them include two very easy normals (0.086 and 0.065). That swap raises AUROC by itself. I have not computed AUROC on the 242 shared images, so I cannot say how much of the gain is real.
- **Specificity:** false positives fell from 22 to 19. One of those is a dropped image (P01743); only two are shared normals that crossed 0.5 (P01461 0.515 → 0.476, P01254 0.513 → 0.492).
- **Paired evidence:** mid-range normals dropped by 0.02–0.05, as designed (P01454 0.704 → 0.658, P01257 0.612 → 0.576, P01471 0.439 → 0.393). Most pneumonias moved by less than 0.02, though a few fell further (P03035 0.464 → 0.408, P03069 0.539 → 0.485).
- **What B did not fix:** the highest-scoring normals did not move (P01508 0.831 → 0.829, P01198 0.780 → 0.780, P01005 0.692 → 0.695). The low-scoring pneumonias did not move either.

B's direction is consistent on two batches and has a clear rationale (an exposure-balanced brightness term), so I keep it. I would put its real effect at about +0.005 AUROC, which is at the limit of what these passes can resolve.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1 | 1 | baseline | 0.8727 | — |
| 2 | 2 | baseline | 0.8792 | — |
| 3 | 3 | baseline | 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted |
| 5 | 2 | B (exposure reference −1.5) | 0.8854 | kept provisionally |
| 6 | 3 | B | 0.8557 | kept |

**The one change in this pass (change C): narrow the haze band so it excludes the heart**

- **What:** the haze channel's grey band now ramps down over 0.50–0.62 instead of 0.60–0.72. The ramp up (0.30–0.42) is unchanged, so the plateau shrinks from 0.42–0.60 to 0.42–0.50.
- **How:** I use the two spare conv1 filters (1 and 15) as relu(m − 0.50) and relu(m − 0.62). The bright-fraction channel still uses filters 7 and 8 and is untouched.
- **Why:** haze has its largest weight (+2 per cell) in the two central columns. Those cells also contain the heart and, in infants, the thymus, which are smooth and about 0.55–0.65 bright. I suspect haze fires on that normal cardiothymic shadow, which would explain why the worst false-positive normals did not respond to change B.
- **Risk:** dense consolidation at 0.55–0.65 no longer counts as haze. It is still picked up by the lung-zone brightness and bright-fraction channels, but some pneumonias may lose score.
- **Bias:** I estimate the lost haze evidence at about 1.5 raw (heart occupies roughly 40% of the four central cells), so the raw bias goes from 9.8 to 11.3. This estimate is rough and does not affect AUROC.

**How I will judge it**

This pass is on batch 1, where B has never been run alone, so the result mixes B and C. I will treat it as an early look only: a result clearly below the batch 1 figures (0.8727 and 0.8718) would count against C. The clean test is the same file on batch 2 against pass 5 (0.8854), and that will decide whether C is kept.

```python
# weights_examples_practice_v7.py
# Baseline + change B (kept) + change C (new): haze band down-ramp moved from 0.60-0.72 to
# 0.50-0.62 using spare conv1 filters 1 and 15, so the smooth cardiothymic shadow is not
# counted as haze. Raw bias 9.8 -> 11.3 to compensate for the removed positive evidence.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    c1w[1, 0] = box;         c1b[1] = -0.50       # 1: relu(m - 0.50)  (change C)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    c1w[15, 0] = box;        c1b[15] = -0.62      # 15: relu(m - 0.62)  (change C)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band AND low edge energy
    #    change C: band ramps up 0.30->0.42, plateau 0.42-0.50, ramps down 0.50->0.62
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 1, -s); ctr(1, 15, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 11.3])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_07.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0275
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.1044
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0137
  fc.bias        (1,)             min +3.3900  max +3.3900  mean +3.3900
PRACTICE PASS 7/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8613 | accuracy 0.7773 | sensitivity 0.7884 | specificity 0.7463
mean P(pneumonia): pneumonia images 0.6943, normal images 0.3637
practice_image_id,label,p_pneumonia
P05368,1,0.4402
P01379,0,0.4217
P01110,0,0.1481
P04289,1,0.4908
P05155,1,0.6786
P05776,1,0.5173
P01743,0,0.5783
P01190,0,0.5402
P04389,1,0.7821
P03861,1,0.8956
P05338,1,0.6661
P02740,1,0.6831
P03241,1,0.7311
P04605,1,0.4235
P03783,1,0.4365
P01107,0,0.5505
P04604,1,0.5258
P05699,1,0.3753
P02496,1,0.1704
P05502,1,0.8494
P00678,0,0.2267
P03021,1,0.6111
P05357,1,0.5129
P05746,1,0.9517
P01914,0,0.6420
P04908,1,0.7405
P04433,1,0.9110
P05168,1,0.8121
P03118,1,0.7112
P03891,1,0.6968
P02974,1,0.3978
P00698,0,0.6395
P01548,0,0.7232
P03352,1,0.7279
P05696,1,0.6994
P02353,1,0.1589
P01763,0,0.2948
P02163,1,0.7967
P00775,0,0.3258
P02179,1,0.8090
P05811,0,0.3952
P04437,1,0.4501
P01654,0,0.2687
P02053,1,0.6906
P03514,1,0.8339
P03434,1,0.9004
P01287,0,0.4743
P03126,1,0.6179
P01915,0,0.3807
P05775,1,0.4424
P05570,1,0.7315
P05057,1,0.5075
P00760,0,0.2810
P04940,1,0.7950
P04256,1,0.4883
P04906,1,0.6075
P03664,1,0.7008
P04954,1,0.3418
P04078,1,0.9379
P05269,1,0.6823
P00952,0,0.0782
P05809,0,0.7022
P04939,1,0.5125
P04495,1,0.7775
P05821,1,0.9239
P01172,0,0.2767
P03015,1,0.7713
P00821,0,0.1927
P01401,0,0.4562
P03024,1,0.8193
P05105,1,0.7325
P01118,0,0.2683
P03846,1,0.8163
P00665,0,0.1327
P05240,1,0.9576
P02183,1,0.9274
P03027,1,0.7898
P01570,0,0.8446
P02533,1,0.6209
P04609,1,0.8874
P04970,1,0.7834
P03860,1,0.3576
P04499,1,0.9092
P03304,1,0.9034
P02531,1,0.3039
P04468,1,0.4208
P02397,1,0.7351
P01128,0,0.2839
P00628,0,0.1078
P02682,1,0.7266
P03858,1,0.6218
P03894,1,0.8300
P05130,1,0.7796
P02273,1,0.8523
P03242,1,0.7123
P04835,1,0.9073
P04814,1,0.7388
P04432,1,0.7623
P03028,1,0.9271
P05226,1,0.9040
P05127,1,0.4836
P04079,1,0.9452
P04955,1,0.3901
P02180,1,0.4135
P04501,1,0.7282
P02504,1,0.7403
P02300,1,0.7582
P04836,1,0.1160
P02743,1,0.6579
P03244,1,0.5730
P04126,1,0.5063
P04443,1,0.4747
P05516,1,0.4597
P03025,1,0.9009
P01360,0,0.1298
P03317,1,0.5025
P02339,1,0.8484
P02973,1,0.7283
P04947,1,0.3860
P00729,0,0.2801
P01931,0,0.4454
P03355,1,0.7246
P04447,1,0.8716
P02554,1,0.9392
P04451,1,0.1445
P03036,1,0.7448
P00862,0,0.1110
P02408,1,0.7657
P05672,1,0.8827
P05738,1,0.9231
P05369,1,0.9275
P03319,1,0.8908
P00816,0,0.2869
P01533,0,0.6873
P01735,0,0.2225
P03639,1,0.8951
P05586,1,0.9035
P00679,0,0.3199
P04490,1,0.9029
P01047,0,0.6579
P02052,1,0.3706
P03026,1,0.7816
P02191,1,0.9613
P05208,1,0.9441
P02797,1,0.8568
P03782,1,0.5655
P00638,0,0.1304
P05808,0,0.8690
P04904,1,0.6689
P02152,1,0.9323
P01972,1,0.8966
P03839,1,0.7509
P03632,1,0.9324
P04483,1,0.5022
P02362,1,0.5540
P02368,1,0.8570
P05807,1,0.8674
P03072,1,0.3322
P03181,1,0.4673
P02272,1,0.9040
P05358,1,0.8903
P01963,1,0.8809
P02207,1,0.7093
P04467,1,0.7547
P02911,1,0.8538
P01109,0,0.2021
P00861,0,0.4919
P03354,1,0.5178
P02033,1,0.2945
P01381,0,0.0276
P00802,0,0.2039
P03294,1,0.8753
P00858,0,0.3510
P04936,1,0.9326
P02777,1,0.8977
P02555,1,0.9050
P02185,1,0.7165
P02080,1,0.4729
P01678,0,0.5765
P01119,0,0.4101
P01032,0,0.3596
P04867,1,0.7853
P00866,0,0.2028
P03929,1,0.3753
P04602,1,0.8388
P03392,1,0.7751
P04128,1,0.6125
P04438,1,0.8927
P05806,1,0.8405
P03269,1,0.6675
P05654,1,0.7642
P05161,1,0.7765
P01388,0,0.1593
P00687,0,0.5569
P01658,0,0.2274
P04907,1,0.9219
P02383,1,0.4684
P02630,1,0.3086
P02752,1,0.8142
P03017,1,0.8234
P01252,0,0.4049
P04309,1,0.3043
P04909,1,0.9084
P01801,0,0.4055
P05408,1,0.8678
P05318,1,0.2768
P03263,1,0.8106
P04260,1,0.6568
P02912,1,0.9227
P04638,1,0.3049
P04158,1,0.5516
P00728,0,0.2820
P04989,1,0.7075
P04449,1,0.7288
P04258,1,0.4382
P03014,1,0.8512
P02681,1,0.8603
P05422,1,0.3705
P02359,1,0.9408
P01707,0,0.5604
P01856,0,0.0256
P05773,1,0.9372
P01978,1,0.9151
P00855,0,0.6467
P04621,1,0.7935
P01023,0,0.1906
P01126,0,0.4996
P03013,1,0.8618
P03533,1,0.8643
P04969,1,0.6664
P01513,0,0.2206
P01950,0,0.7689
P05442,1,0.4122
P05026,1,0.8433
P01444,0,0.1718
P02184,1,0.8173
P03182,1,0.7762
P05375,1,0.7273
P01543,0,0.4363
P02503,1,0.1085
P00746,0,0.5145
P04905,1,0.6865
P04496,1,0.5764
P00797,0,0.1268
P04068,1,0.8367
P01662,0,0.2423
P02776,1,0.7148
P01122,0,0.4466
P03122,1,0.5849
P02392,1,0.3825
P05745,1,0.3567
P01314,0,0.0742
P02270,1,0.8089
P03349,1,0.8117
P01274,0,0.2058
P03034,1,0.9644

## FABLE52 (turn 7)

**PRACTICE PASS 8**

**Result of pass 7 (change C): reverted**

Change C narrowed the haze band so it would exclude the heart, and it made things worse on batch 1.

| Batch 1 | Weights | AUROC | Sensitivity | Specificity | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 1 | baseline | 0.8727 | 0.785 | 0.800 | 0.688 / 0.321 |
| Pass 4 | A | 0.8718 | 0.796 | 0.769 | 0.698 / 0.337 |
| Pass 7 | B + C | 0.8613 | 0.788 | 0.746 | 0.694 / 0.364 |

- **Confounds:** this is not a clean comparison. B has never been run alone on batch 1, and pass 7 shares only 228 of its 256 images with pass 1 (242 with pass 4). Since B helped slightly on the other two batches, the drop of about 0.011 is probably C's doing, but I cannot put a precise number on it.
- **Paired evidence against C:** I raised the bias, so every score should have risen a little. Instead, the dense pneumonias fell (P03434 0.952 → 0.900, P02053 0.781 → 0.691, P05269 0.759 → 0.682, P05408 0.917 → 0.868). Most borderline normals rose (P05808 0.841 → 0.869, P01047 0.614 → 0.658, P00855 0.590 → 0.647, P01950 0.726 → 0.769).
- **The intended targets did not respond:** the worst false-positive normals barely moved (P01570 0.848 → 0.845, P01548 0.747 → 0.723).
- **What this means:** the gap between class means shrank from about 0.37 to 0.33. Smooth tissue at brightness 0.50–0.62 in the lung zone is more common in pneumonia than in normals, so removing it took away real evidence. My idea that the haze channel was firing on the normal heart and thymus was wrong.

I said in pass 7 that a clean run on batch 2 would decide C. I am reverting it without that run. The per-image movements go against the mechanism I proposed, and I would rather not spend a pass confirming a change I now expect to be harmful. This is a judgement from confounded data, not a clean measurement.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1 | 1 | baseline | 0.8727 | — |
| 2 | 2 | baseline | 0.8792 | — |
| 3 | 3 | baseline | 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted |
| 5 | 2 | B (exposure reference −1.5) | 0.8854 | kept provisionally |
| 6 | 3 | B | 0.8557 | kept; real gain probably about +0.005 |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | C reverted |

Of three designed changes so far, one gave a small gain, one did nothing and one hurt. The network is still essentially the pass 1 design plus B.

**The one change in this pass (change D): remove the fine-detail channel from the decision**

- **What:** conv2 channel 10 (centre-surround energy) gets fc weight 0. It was −0.3 per lung-zone cell, counted towards normal.
- **Why:** its sign was the least certain choice in the original design. Crisp rib edges raise fine detail in normal films, but the four gradient channels and the rib-contrast channel already measure that. Fine detail also rises with interstitial markings and patchy infiltrates, and with film grain and resampling artefacts, which have nothing to do with disease and will differ at another hospital.
- **Reading the result:** if AUROC drops, the channel was useful as normal evidence and I restore it. If AUROC is unchanged, I leave it out, since a channel that depends on noise is a liability on the other hospital. If AUROC rises clearly, I will consider testing a small positive weight.
- **Bias:** I estimate the removed term at about −0.4 raw (weights summing to 1.8, mean activation roughly 0.2). The raw bias goes from 9.8 to 9.4. This does not affect AUROC.

Filters 1 and 15 are back to zero, and the haze band is back to its original 0.42–0.60 plateau.

**How I will judge it**

This pass shares 242 of its 256 images with pass 5 (B alone, AUROC 0.8854), so it is a near-paired comparison with a single change. The keep threshold is the same as before, about 0.005, and I will check the per-image movements as well as the headline number.

```python
# weights_examples_practice_v8.py
# Baseline + change B (kept). Change C (pass 7) reverted. Change D (new): fine-detail channel
# (conv2 ch 10) gets fc weight 0 instead of -0.3 per lung-zone cell; raw bias 9.8 -> 9.4.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros; change C reverted)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros; change C reverted)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy (still computed; fc weight set to 0 by change D)
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * L                              # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = 0.0 * L                              # change D: fine detail not used
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 9.4])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_08.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0127
  fc.bias        (1,)             min +2.8200  max +2.8200  mean +2.8200
PRACTICE PASS 8/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8815 | accuracy 0.7891 | sensitivity 0.7602 | specificity 0.8833
mean P(pneumonia): pneumonia images 0.6604, normal images 0.2812
practice_image_id,label,p_pneumonia
P02454,1,0.0715
P01235,0,0.5555
P05460,1,0.5480
P05121,1,0.9495
P04431,1,0.2653
P05569,1,0.7248
P02954,1,0.7028
P03116,1,0.9032
P05794,1,0.8758
P02396,1,0.7399
P02034,1,0.8738
P02763,1,0.6000
P01686,0,0.1167
P04081,1,0.3279
P01862,0,0.2071
P02953,1,0.9302
P05374,1,0.9150
P00791,0,0.3678
P04440,1,0.1859
P03413,1,0.8014
P05818,1,0.8500
P03083,1,0.6539
P04067,1,0.6392
P04990,1,0.7219
P01635,0,0.2101
P03634,1,0.8853
P03198,1,0.8183
P03303,1,0.7142
P02896,1,0.6501
P01036,0,0.3585
P02571,1,0.1959
P03637,1,0.6943
P01677,0,0.0826
P03859,1,0.3261
P02569,1,0.8892
P04159,1,0.7910
P02584,1,0.9063
P04290,1,0.8845
P03270,1,0.8156
P02873,1,0.6296
P04072,1,0.4431
P02132,1,0.7371
P05469,1,0.2608
P05028,1,0.8911
P03893,1,0.3622
P05587,1,0.3075
P04607,1,0.5888
P05241,1,0.8522
P00701,0,0.4554
P02267,1,0.8237
P02583,1,0.4571
P00661,0,0.0795
P02888,1,0.4855
P02987,1,0.8690
P01294,0,0.4949
P05793,1,0.8828
P03336,1,0.7433
P05239,1,0.9036
P01211,0,0.0538
P03730,1,0.6215
P03322,1,0.6454
P04339,1,0.6438
P02073,1,0.8516
P04452,1,0.8643
P02679,1,0.7859
P01984,1,0.1414
P03271,1,0.7063
P01883,0,0.1399
P04120,1,0.4738
P05126,1,0.7849
P01922,0,0.1920
P04088,1,0.1065
P01474,0,0.1247
P02169,1,0.8628
P01736,0,0.1965
P01783,0,0.5286
P05717,1,0.9042
P04637,1,0.9110
P01997,1,0.0535
P05106,1,0.7954
P01250,0,0.0769
P05125,1,0.8139
P02952,1,0.8293
P03665,1,0.7428
P01206,0,0.1958
P03725,1,0.8129
P01794,0,0.1193
P00620,0,0.4322
P00856,0,0.2870
P01728,0,0.3054
P04868,1,0.6628
P05517,1,0.5299
P01304,0,0.0931
P01479,0,0.2560
P04778,1,0.8588
P02081,1,0.8836
P03845,1,0.7479
P01279,0,0.3218
P04338,1,0.5827
P01313,0,0.3649
P02038,1,0.7420
P04105,1,0.8661
P03320,1,0.8919
P02268,1,0.9486
P04073,1,0.8067
P03438,1,0.8746
P01404,0,0.5335
P03840,1,0.9230
P05616,1,0.5185
P03372,1,0.8761
P05805,1,0.8500
P02095,1,0.8952
P00753,0,0.2364
P04066,1,0.0711
P03857,1,0.7815
P04341,1,0.4545
P03223,1,0.4843
P00639,0,0.3525
P01483,0,0.4083
P02784,1,0.8244
P04082,1,0.4757
P01821,0,0.2898
P04505,1,0.5360
P02556,1,0.5069
P05029,1,0.9163
P04834,1,0.6587
P04816,1,0.3754
P05304,1,0.8158
P02100,1,0.9422
P04952,1,0.4646
P02842,1,0.4735
P05494,1,0.5933
P02874,1,0.7912
P05737,1,0.8318
P04606,1,0.6831
P04257,1,0.6901
P05634,1,0.8469
P01028,0,0.1912
P04209,1,0.7433
P04815,1,0.4513
P03022,1,0.8309
P03295,1,0.8964
P04497,1,0.8689
P01342,0,0.1984
P03849,1,0.3989
P05209,1,0.9213
P00745,0,0.1370
P01035,0,0.3881
P02561,1,0.6148
P01422,0,0.0953
P02364,1,0.1278
P04938,1,0.5373
P05242,1,0.8730
P03316,1,0.8583
P05548,1,0.6327
P02913,1,0.7571
P03121,1,0.5496
P05030,1,0.9191
P01502,0,0.3889
P01300,0,0.0801
P00663,0,0.6067
P02916,1,0.8987
P05412,1,0.9455
P02645,1,0.8828
P04991,1,0.7408
P04311,1,0.0956
P01819,0,0.0896
P04259,1,0.6195
P02988,1,0.0808
P03856,1,0.5264
P01611,0,0.1443
P00946,0,0.3254
P00770,0,0.1528
P05612,1,0.7362
P05243,1,0.9408
P01258,0,0.1713
P04127,1,0.6892
P04968,1,0.8435
P05585,1,0.0142
P02181,1,0.6871
P05160,1,0.5337
P00954,0,0.4904
P03245,1,0.4539
P01013,0,0.4140
P04125,1,0.6571
P02369,1,0.2949
P03638,1,0.6282
P02384,1,0.2205
P05518,1,0.8790
P03848,1,0.1081
P02026,1,0.7130
P03196,1,0.7078
P04070,1,0.4497
P03779,1,0.1410
P01690,0,0.0593
P00803,0,0.1849
P04064,1,0.6645
P05128,1,0.8016
P04951,1,0.3978
P02570,1,0.4093
P04157,1,0.9259
P04279,1,0.8611
P05059,1,0.2757
P01681,0,0.1059
P01403,0,0.3511
P01615,0,0.0522
P02898,1,0.6292
P01010,0,0.6698
P04953,1,0.6795
P02619,1,0.2976
P05554,1,0.8210
P04779,1,0.4119
P02917,1,0.1601
P03669,1,0.9627
P03636,1,0.9133
P02680,1,0.8363
P03371,1,0.8951
P04069,1,0.8036
P03728,1,0.7308
P01660,0,0.2185
P00863,0,0.2249
P04435,1,0.5266
P05245,1,0.8141
P04210,1,0.5464
P03023,1,0.7791
P03847,1,0.6499
P05583,1,0.4032
P02074,1,0.7279
P04207,1,0.7478
P02644,1,0.7985
P01117,0,0.3793
P02512,1,0.7393
P04448,1,0.4052
P02965,1,0.2817
P04233,1,0.6700
P00648,0,0.7053
P05819,1,0.5018
P03453,1,0.8782
P03726,1,0.6836
P04608,1,0.4224
P04280,1,0.6882
P05210,1,0.5809
P00654,0,0.4924
P01522,0,0.0831
P04445,1,0.9134
P03663,1,0.9087
P01490,0,0.6029
P05207,1,0.2675
P03114,1,0.7335
P05251,1,0.8375
P00747,0,0.4327
P05356,1,0.8569
P03729,1,0.3539
P02494,1,0.9611
P02532,1,0.8611
P03781,1,0.8486

## FABLE52 (turn 8)

**PRACTICE PASS 9**

**Result of pass 8 (change D): reverted, fine-detail channel restored**

Change D set the fine-detail channel's weight to zero. On batch 2:

| Batch 2 | Weights | AUROC | Sensitivity | Specificity | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 5 | B | 0.8854 | 0.763 | 0.871 | 0.673 / 0.284 |
| Pass 8 | B + D | 0.8815 | 0.760 | 0.883 | 0.660 / 0.281 |

- **Size of the change:** −0.004 is inside my 0.005 threshold, and 14 of the 256 images differ (62 normals in pass 5, 60 in pass 8). On AUROC alone this counts as "unchanged".
- **My pre-stated rule:** I said in pass 8 that I would leave the channel out if AUROC was unchanged. I am departing from that, for the reason below.
- **Paired evidence:** the shared images show the channel was working in the direction I designed it for.
  - Typical pneumonias lost a little score (P02569 0.896 → 0.889, P04159 0.805 → 0.791, P03083 0.661 → 0.654).
  - Confident normals gained (P01677 0.077 → 0.083, P00661 0.075 → 0.080, P01211 0.049 → 0.054).
  - So fine detail is higher in crisp normal films than in typical pneumonias, and removing it slightly narrowed the gap.
- **Limits:** the channel mostly repeats what the other channels already say.
  - The high-scoring normals moved like pneumonias (P01010 0.684 → 0.670, P00648 0.711 → 0.705).
  - The crisp low-scoring pneumonias moved like normals (P05585 0.0125 → 0.0142).
  - It does not help with either group of hard cases.

I restore the weight to −0.3. The sign is confirmed, the effect is small, and the concern about noise at another hospital remains. I do not plan to strengthen it.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1 | 1 | baseline | 0.8727 | — |
| 2 | 2 | baseline | 0.8792 | — |
| 3 | 3 | baseline | 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted |
| 5 | 2 | B (exposure reference −1.5) | 0.8854 | kept provisionally |
| 6 | 3 | B | 0.8557 | kept; real gain probably about +0.005 |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | C reverted |
| 8 | 2 | B + D (fine detail off) | 0.8815 | D reverted |

Four designed changes have produced one small gain. The network is still the pass 1 design plus B.

**The one change in this pass (change E): raise the haze weight from 2.0 to 3.0**

- **What:** the haze channel (mid-grey and smooth, conv2 channel 1) gets fc weight 3.0 instead of 2.0, on the same central lung-zone map.
- **Why:** pass 7 was an accidental test of this channel. Removing the 0.50–0.62 part of the haze band cost about 0.011 AUROC. Dense pneumonias lost much more score than the hard normals did: P03434 fell 0.952 → 0.900 and P02053 fell 0.781 → 0.691 despite a higher bias, while P01570 stayed at 0.848 → 0.845. So smooth mid-grey lung is one of the few signals that separates pneumonias from the hard normals, and the original weight of 2.0 was only a guess.
- **Risk:** removing part of a signal hurting does not prove that adding more helps. The hard normals also carry some haze, and the mid-range images in pass 7 moved in mixed directions. I expect a small effect either way.
- **Bias:** I estimate haze evidence near the decision boundary at about 3 raw, so a 50% increase adds about 1.5. The raw bias goes from 9.8 to 8.3. This is rough and does not affect AUROC.

**How I will judge it**

This pass is on batch 3 and shares 242 of its 256 images with pass 6 (B alone, AUROC 0.8557), so it is a single change against a near-paired reference. I keep E only if AUROC rises by about 0.005 or more and the paired movements show pneumonias gaining relative to the high-scoring normals (P01508, P01198, P01467, P01941). Otherwise I revert it.

```python
# weights_examples_practice_v9.py
# Baseline + change B (kept). Change D (pass 8) reverted: fine-detail weight back to -0.3.
# Change E (new): haze channel (conv2 ch 1) fc weight 2.0 -> 3.0; raw bias 9.8 -> 8.3.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 3.0 * Lc                              # change E: haze -> pneumonia (was 2.0)
    fw[2] = -0.6 * L                              # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal (change D reverted)
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 8.3])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_09.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.9000  mean -0.0107
  fc.bias        (1,)             min +2.4900  max +2.4900  mean +2.4900
PRACTICE PASS 9/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8567 | accuracy 0.7617 | sensitivity 0.7541 | specificity 0.7808
mean P(pneumonia): pneumonia images 0.6527, normal images 0.2783
practice_image_id,label,p_pneumonia
P02407,1,0.9652
P03370,1,0.5502
P05635,1,0.6237
P02509,1,0.1551
P03350,1,0.8999
P02076,1,0.6373
P05810,0,0.5953
P02778,1,0.6562
P03458,1,0.8892
P03068,1,0.6643
P01396,0,0.0271
P01145,0,0.2622
P05774,1,0.6164
P00695,0,0.3282
P04080,1,0.1749
P03662,1,0.8210
P05718,1,0.7717
P05642,1,0.6380
P01675,0,0.0607
P05740,1,0.2325
P02182,1,0.7478
P03115,1,0.6016
P04160,1,0.7957
P04387,1,0.6513
P03495,1,0.8664
P04430,1,0.7014
P04489,1,0.8296
P01928,0,0.0493
P01903,0,0.0122
P01685,0,0.0553
P01303,0,0.0909
P00718,0,0.4664
P04427,1,0.2240
P02816,1,0.5969
P03855,1,0.4841
P04071,1,0.7432
P05166,1,0.7147
P03272,1,0.8196
P04488,1,0.9199
P01236,0,0.3007
P03393,1,0.9144
P01170,0,0.0671
P05056,1,0.7792
P05224,1,0.8923
P03318,1,0.9227
P04446,1,0.6533
P04444,1,0.7130
P05380,1,0.9322
P02781,1,0.8928
P03016,1,0.7209
P01059,0,0.0540
P04123,1,0.0913
P04091,1,0.7192
P02914,1,0.9244
P02079,1,0.4776
P05525,1,0.5454
P01550,0,0.2559
P02550,1,0.5868
P00768,0,0.0679
P01373,0,0.3082
P04090,1,0.8864
P04910,1,0.5755
P05725,1,0.7338
P01769,0,0.0264
P01692,0,0.1222
P02955,1,0.7760
P03086,1,0.8385
P04502,1,0.9370
P05167,1,0.1842
P05107,1,0.7763
P05804,1,0.6478
P01867,0,0.4905
P01498,0,0.0964
P03631,1,0.8677
P05032,1,0.5035
P02358,1,0.7749
P05225,1,0.8882
P02551,1,0.6385
P05580,1,0.9173
P05058,1,0.8937
P02164,1,0.1031
P00789,0,0.0603
P01198,0,0.7825
P00854,0,0.6701
P02915,1,0.8875
P01021,0,0.1072
P05641,1,0.8261
P01962,1,0.7346
P03373,1,0.8436
P04491,1,0.6907
P03222,1,0.6616
P02558,1,0.3960
P01111,0,0.6126
P03199,1,0.6856
P04340,1,0.4487
P04482,1,0.6159
P04310,1,0.7226
P05120,1,0.8973
P05027,1,0.8418
P05653,1,0.2520
P02068,1,0.5334
P04292,1,0.8702
P04988,1,0.8078
P03351,1,0.8432
P01508,0,0.8529
P02037,1,0.8482
P05252,1,0.9141
P05031,1,0.2150
P05159,1,0.4996
P05421,1,0.8917
P02178,1,0.5773
P01046,0,0.2357
P00749,0,0.1444
P03117,1,0.4658
P02067,1,0.9156
P01461,0,0.3804
P02972,1,0.9761
P01334,0,0.2434
P01689,0,0.3523
P01998,1,0.6852
P03454,1,0.4686
P04426,1,0.0945
P02476,1,0.7890
P05060,1,0.3005
P04500,1,0.8992
P04869,1,0.6535
P04208,1,0.2930
P02548,1,0.2707
P03780,1,0.2553
P02796,1,0.5924
P01399,0,0.1208
P04089,1,0.7830
P02131,1,0.1065
P04504,1,0.8118
P03542,1,0.7419
P01382,0,0.6491
P03727,1,0.7053
P00751,0,0.3531
P01326,0,0.0991
P01566,0,0.1744
P01603,0,0.0379
P04232,1,0.9145
P04837,1,0.8462
P03670,1,0.9521
P04603,1,0.7885
P01512,0,0.1344
P02365,1,0.1300
P02782,1,0.6467
P05270,1,0.7577
P02271,1,0.9144
P03635,1,0.6149
P03305,1,0.8910
P04623,1,0.5206
P00734,0,0.2147
P02798,1,0.7452
P02557,1,0.1445
P02398,1,0.3093
P02101,1,0.7958
P01238,0,0.0420
P04124,1,0.7712
P04946,1,0.3679
P02508,1,0.9614
P02540,1,0.8625
P04498,1,0.7063
P05537,1,0.9371
P03534,1,0.6738
P01817,0,0.1575
P03048,1,0.5171
P05823,1,0.4416
P05739,1,0.9678
P02477,1,0.2254
P05555,1,0.4824
P01804,0,0.1604
P00776,0,0.5528
P01141,0,0.1798
P02631,1,0.4144
P00684,0,0.0107
P00853,0,0.6060
P01176,0,0.0799
P00798,0,0.5646
P01005,0,0.7039
P00840,0,0.2521
P03315,1,0.9747
P04436,1,0.7742
P02027,1,0.5744
P01564,0,0.6260
P04503,1,0.9636
P01402,0,0.2805
P04450,1,0.8899
P01254,0,0.3999
P03087,1,0.8868
P01467,0,0.7786
P00748,0,0.1212
P05165,1,0.1337
P04429,1,0.8057
P03047,1,0.5781
P04119,1,0.3085
P03120,1,0.5041
P01971,1,0.8585
P03035,1,0.3088
P04428,1,0.7523
P04639,1,0.4716
P03129,1,0.6803
P02553,1,0.6643
P02360,1,0.6449
P04622,1,0.2778
P01941,0,0.7517
P01243,0,0.0708
P05673,1,0.8568
P05584,1,0.6633
P01698,0,0.1828
P04487,1,0.7384
P02620,1,0.4841
P04434,1,0.8497
P03069,1,0.3921
P02124,1,0.9350
P05055,1,0.7081
P01542,0,0.0650
P01800,0,0.2323
P01471,0,0.3065
P05615,1,0.8650
P00857,0,0.1869
P02783,1,0.6792
P01973,1,0.6228
P01171,0,0.1214
P04937,1,0.8932
P04439,1,0.4020
P04777,1,0.9042
P03243,1,0.2287
P01218,0,0.0758
P01150,0,0.1484
P03374,1,0.8551
P01390,0,0.3586
P02552,1,0.7804
P00977,0,0.5325
P02779,1,0.2740
P02361,1,0.0654
P05590,1,0.8900
P03516,1,0.9264
P00852,0,0.2038
P04833,1,0.6877
P03180,1,0.7315
P02897,1,0.0645
P02455,1,0.4372
P03892,1,0.6510
P04388,1,0.9401
P00874,0,0.1740
P05558,1,0.6402
P01454,0,0.5635
P00761,0,0.6615
P01805,0,0.1378
P03668,1,0.2626
P04104,1,0.8121
P05129,1,0.7290
P01586,0,0.0673
P02208,1,0.1001

## FABLE52 (turn 9)

**PRACTICE PASS 10**

This file is identical to passes 5 and 6 (baseline plus change B); only the name and header comment differ. It is a reference run on batch 1, where B has never been measured alone.

**Result of pass 9 (change E): reverted**

Change E raised the haze weight from 2.0 to 3.0. On batch 3:

| Batch 3 | Weights | AUROC | Sensitivity | Specificity | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 6 | B | 0.8557 | 0.810 | 0.736 | 0.685 / 0.329 |
| Pass 9 | B + E | 0.8567 | 0.754 | 0.781 | 0.653 / 0.278 |

- **Size of the change:** +0.001 is far below my 0.005 threshold. The 14 swapped images also favour pass 9: the three normals that dropped out scored 0.62, 0.58 and 0.45, while three of the four that came in scored 0.03, 0.26 and 0.33. The real effect is zero or slightly negative.
- **The test I set failed:** I said pneumonias had to gain relative to the high-scoring normals. They did not.
  - The worst normals rose, even though I lowered the bias: P01508 0.829 → 0.853, P01198 0.780 → 0.783, P01005 0.695 → 0.704.
  - Mid-range pneumonias fell about as much as mid-range normals: pneumonias P03035 0.408 → 0.309 and P03069 0.485 → 0.392, against normals P01461 0.476 → 0.380 and P01254 0.492 → 0.400.
  - Only the pneumonias that were already confident gained: P04502 0.919 → 0.937, P04388 0.909 → 0.940.
- **What this means:** more haze weight stretches the scores apart but does not reorder them. The hard normals carry as much haze as the typical pneumonias, so this channel cannot separate them.
- **Bias:** my compensation overshot, so sensitivity fell and specificity rose. This is irrelevant now that E is reverted.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1 | 1 | baseline | 0.8727 | — |
| 2 | 2 | baseline | 0.8792 | — |
| 3 | 3 | baseline | 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted |
| 5 | 2 | B (exposure reference −1.5) | 0.8854 | kept provisionally |
| 6 | 3 | B | 0.8557 | kept; real gain probably about +0.005 |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | C reverted |
| 8 | 2 | B + D (fine detail off) | 0.8815 | D reverted |
| 9 | 3 | B + E (haze weight 3.0) | 0.8567 | E reverted |

Five designed changes have produced one small gain. The hard normals look like pneumonia on brightness, haze and edges alike. I have not found a hand-designed feature that separates them, and I may not find one.

**Why this pass is a reference run**

- Batch 1 has only been run with the baseline (pass 1), with A (pass 4) and with B + C (pass 7). Any new change tested here would be mixed up with the removal of C.
- This pass shares 242 of its 256 images with pass 7. It therefore gives a clean measurement of what C cost, which I reverted on confounded evidence.
- It also gives the paired B-alone reference that later batch 1 passes will need.
- It is a third check on B. If B alone scores clearly below the earlier batch 1 baseline figures (0.8727 and 0.8718, on partly different images), I will reconsider keeping B.

**Next change, to be tested from pass 11**

I plan to move weight from the absolute-brightness group to the structure group (rib contrast and edge channels). Structure depends less on exposure, so it should transfer better to another hospital. Given pass 9, I do not expect it to fix the hard normals, and I will keep it only if it meets the same 0.005 threshold.

```python
# weights_examples_practice_v10.py
# Identical weights to v5/v6: baseline + change B (exposure reference -1.5 on rows 0 and 3 of
# conv2 ch 3, raw bias 9.8). Changes A, C, D, E all reverted. Reference run on batch 1.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia (change E reverted)
    fw[2] = -0.6 * L                              # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * L                          # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 9.8])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_10.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0137
  fc.bias        (1,)             min +2.9400  max +2.9400  mean +2.9400
PRACTICE PASS 10/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8602 | accuracy 0.7773 | sensitivity 0.7801 | specificity 0.7692
mean P(pneumonia): pneumonia images 0.6793, normal images 0.3374
practice_image_id,label,p_pneumonia
P05407,1,0.5204
P04336,1,0.5720
P04337,1,0.6036
P04950,1,0.6949
P05244,1,0.9669
P02391,1,0.9405
P02549,1,0.3327
P03353,1,0.8986
P01558,0,0.6199
P05054,1,0.8725
P01773,0,0.4461
P01257,0,0.5764
P03633,1,0.7628
P03383,1,0.8890
P05368,1,0.3787
P01379,0,0.3539
P01110,0,0.1204
P04289,1,0.4334
P05155,1,0.7188
P05776,1,0.4265
P01743,0,0.5694
P01190,0,0.5111
P04389,1,0.8340
P03861,1,0.9060
P05338,1,0.6012
P02740,1,0.6265
P03241,1,0.6733
P04605,1,0.3712
P03783,1,0.3560
P01107,0,0.4544
P04604,1,0.5555
P05699,1,0.2896
P02496,1,0.1366
P05502,1,0.8449
P00678,0,0.1625
P03021,1,0.5778
P05357,1,0.5081
P05746,1,0.9315
P01914,0,0.5613
P04908,1,0.7434
P04433,1,0.8990
P05168,1,0.7655
P03118,1,0.6343
P03891,1,0.6380
P02974,1,0.3338
P00698,0,0.6213
P01548,0,0.7459
P03352,1,0.6817
P05696,1,0.6168
P02353,1,0.1190
P01763,0,0.2260
P02163,1,0.7466
P00775,0,0.2683
P02179,1,0.7370
P05811,0,0.3561
P04437,1,0.4189
P01654,0,0.2180
P02053,1,0.7829
P03514,1,0.7975
P03434,1,0.9517
P01287,0,0.4134
P03126,1,0.5339
P01915,0,0.3271
P05775,1,0.4202
P05570,1,0.7633
P05057,1,0.4475
P00760,0,0.2300
P04940,1,0.7354
P04256,1,0.5206
P04906,1,0.6199
P03664,1,0.7423
P04954,1,0.2903
P04078,1,0.9628
P05269,1,0.7676
P00952,0,0.0574
P05809,0,0.6207
P04939,1,0.5604
P04495,1,0.8044
P05821,1,0.9298
P01172,0,0.2081
P03015,1,0.7604
P00821,0,0.1412
P01401,0,0.3732
P03024,1,0.7795
P05105,1,0.7355
P01118,0,0.2050
P03846,1,0.7779
P00665,0,0.0959
P05240,1,0.9812
P02183,1,0.9511
P03027,1,0.8386
P01570,0,0.8093
P02533,1,0.5461
P04609,1,0.8471
P04970,1,0.7741
P03860,1,0.2700
P04499,1,0.9202
P03304,1,0.8843
P02531,1,0.2510
P04468,1,0.4098
P02397,1,0.7444
P01128,0,0.2734
P00628,0,0.0754
P02682,1,0.6475
P03858,1,0.5464
P03894,1,0.7903
P05130,1,0.7124
P02273,1,0.8851
P03242,1,0.6943
P04835,1,0.8901
P04814,1,0.7374
P04432,1,0.8163
P03028,1,0.9500
P05226,1,0.9432
P05127,1,0.5136
P04079,1,0.9677
P04955,1,0.2974
P02180,1,0.3574
P04501,1,0.6410
P02504,1,0.6571
P02300,1,0.7035
P04836,1,0.0883
P02743,1,0.5941
P03244,1,0.4789
P04126,1,0.4793
P04443,1,0.4333
P05516,1,0.3995
P03025,1,0.8766
P01360,0,0.0940
P03317,1,0.4963
P02339,1,0.8148
P02973,1,0.7655
P04947,1,0.3172
P00729,0,0.2350
P01931,0,0.3979
P03355,1,0.6816
P04447,1,0.8797
P02554,1,0.9177
P04451,1,0.0995
P03036,1,0.6721
P00862,0,0.0867
P02408,1,0.6883
P05672,1,0.8833
P05738,1,0.9079
P05369,1,0.9562
P03319,1,0.9099
P00816,0,0.2496
P01533,0,0.6054
P01735,0,0.1677
P03639,1,0.8865
P05586,1,0.9426
P00679,0,0.2519
P04490,1,0.8728
P01047,0,0.6002
P02052,1,0.3324
P03026,1,0.7262
P02191,1,0.9816
P05208,1,0.9695
P02797,1,0.8005
P03782,1,0.6096
P00638,0,0.1014
P05808,0,0.8244
P04904,1,0.6195
P02152,1,0.9290
P01972,1,0.8647
P03839,1,0.7537
P03632,1,0.9449
P04483,1,0.5385
P02362,1,0.6130
P02368,1,0.8314
P05807,1,0.9078
P03072,1,0.2573
P03181,1,0.3618
P02272,1,0.9192
P05358,1,0.8635
P01963,1,0.8586
P02207,1,0.6682
P04467,1,0.6792
P02911,1,0.8141
P01109,0,0.1568
P00861,0,0.4278
P03354,1,0.5427
P02033,1,0.2895
P01381,0,0.0196
P00802,0,0.1444
P03294,1,0.8795
P00858,0,0.2733
P04936,1,0.9287
P02777,1,0.8578
P02555,1,0.8941
P02185,1,0.7654
P02080,1,0.4692
P01678,0,0.5888
P01119,0,0.3275
P01032,0,0.2879
P04867,1,0.7692
P00866,0,0.1812
P03929,1,0.3397
P04602,1,0.7991
P03392,1,0.8009
P04128,1,0.5340
P04438,1,0.8646
P05806,1,0.8005
P03269,1,0.6494
P05654,1,0.6966
P05161,1,0.7391
P01388,0,0.1443
P00687,0,0.4926
P01658,0,0.1952
P04907,1,0.9232
P02383,1,0.3739
P02630,1,0.2422
P02752,1,0.7747
P03017,1,0.8715
P01252,0,0.3207
P04309,1,0.2784
P04909,1,0.8995
P01801,0,0.3499
P05408,1,0.9142
P05318,1,0.2856
P03263,1,0.7503
P04260,1,0.7056
P02912,1,0.9493
P04638,1,0.2505
P04158,1,0.5082
P00728,0,0.2139
P04989,1,0.7330
P04449,1,0.6543
P04258,1,0.4157
P03014,1,0.8077
P02681,1,0.8267
P05422,1,0.3667
P02359,1,0.9104
P01707,0,0.4672
P01856,0,0.0193
P05773,1,0.9229
P01978,1,0.9342
P00855,0,0.5679
P04621,1,0.7878
P01023,0,0.1440
P01126,0,0.4833
P03013,1,0.8876
P03533,1,0.8575
P04969,1,0.6264
P01513,0,0.1562
P01950,0,0.7308
P05442,1,0.3572
P05026,1,0.8532
P01444,0,0.1408
P02184,1,0.8381
P03182,1,0.7500
P05375,1,0.7710
P01543,0,0.3895
P02503,1,0.0747
P00746,0,0.4543
P04905,1,0.7252

## FABLE52 (turn 10)

**PRACTICE PASS 11**

**Result of pass 10 (B alone on batch 1): it corrects two things I said earlier**

| Batch 1 | Weights | First image index | AUROC | Sens. | Spec. | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|---|
| Pass 1 | baseline | 0 | 0.8727 | 0.785 | 0.800 | 0.688 / 0.321 |
| Pass 4 | A | 768 | 0.8718 | 0.796 | 0.769 | 0.698 / 0.337 |
| Pass 7 | B + C | 754 | 0.8613 | 0.788 | 0.746 | 0.694 / 0.364 |
| Pass 10 | B | 740 | 0.8602 | 0.780 | 0.769 | 0.679 / 0.337 |

**Correction 1: change C did not cost 0.011 AUROC.**
- With C removed, the same batch scores 0.8602 against 0.8613 with C, and 242 of the 256 images are shared. C's effect on AUROC is about zero.
- In pass 8 I attributed the drop from 0.8727 to C. That was wrong.
- Pass 9's change E was motivated by that reading, so its rationale was unsound too. E was neutral and is already reverted, so no weight in the current file depends on the mistake.
- C stays out: it has no measured benefit, and it slightly narrowed the gap between class means (0.330 with C, 0.342 without).

**Correction 2: batch composition moves AUROC more than my 0.005 keep threshold.**
- The window slides by 14 images each cycle, so pass 10 shares only 214 images with pass 1.
- The 10 normals that left since pass 1 were easy, with mean score 0.25 under baseline weights.
- The 10 normals that replaced them are hard, with mean score 0.44. They include P01558 (0.62), P01257 (0.58), P01743 (0.57) and P01914 (0.56), and they scored about the same under baseline weights in passes 3 and 4.
- This swap accounts for much of the fall from 0.873 to 0.860, with no weight change involved. I have not computed AUROC on the shared images only, so I cannot say how much.

**What this means for change B**
- I said I would reconsider B if it scored clearly below the batch 1 baseline. It did, by 0.0125, but the comparison is not like-for-like for the reason above.
- On the 214 shared images B moved scores the way it was designed to, though weakly. High normals fell a little: P01570 0.848 → 0.809, P01533 0.647 → 0.605, P05809 0.652 → 0.621. Pneumonias moved less on average, though some fell too, such as P03118 0.679 → 0.634.
- B is not established by AUROC on any batch. Its earlier gains of +0.006 and +0.0125 were also partly composition effects.
- I keep B because the exposure-balanced design is sound and the paired movements point the right way on all three batches, not because it is a measured improvement.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1–3 | 1, 2, 3 | baseline | 0.8727, 0.8792, 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted, no effect |
| 5, 6 | 2, 3 | B (exposure reference −1.5) | 0.8854, 0.8557 | kept on design grounds; gain unproven |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | reverted; neutral, not harmful as I first claimed |
| 8 | 2 | B + D (fine detail off) | 0.8815 | reverted; channel has the designed sign, small effect |
| 9 | 3 | B + E (haze weight 3.0) | 0.8567 | reverted, no effect |
| 10 | 1 | B | 0.8602 | reference run |

Five designed changes have produced no gain I can demonstrate. The design sits at about 0.86–0.88 depending on the batch.

**The one change in this pass (change F): structure channels × 1.5**

- **What:** the fc weight of the rib-contrast channel (conv2 channel 2) goes from −0.6 to −0.9, and the four edge-polarity channels (6–9) go from −0.4 to −0.6, on the same lung-zone map.
- **Why:** edge contrast depends on differences within the film, not on absolute grey level. It should survive a different hospital's exposure better than the thresholded dark and haze channels.
- **What I expect:** probably little. Pass 9 showed that the hard normals resemble pneumonia on haze, and they may do so on edges as well. If so, this will stretch the scores without reordering them.
- **Bias:** I estimate structure evidence near the boundary at roughly −3 raw, so the 50% increase adds about −1.5. The raw bias goes from 9.8 to 11.3. This is a rough guess and does not affect AUROC.

**How I will judge it**

- **References:** this pass covers image indices 214–469. It shares 242 images with pass 8 (B + D, 0.8815) and 228 with pass 5 (B, 0.8854). Neither is a clean paired reference.
- **AUROC rule:** given what pass 10 showed, I will treat a headline difference under about 0.01 as no evidence either way.
- **Paired test:** I keep F only if the hard normals fall relative to mid-range pneumonias on the shared images. The normals to watch are P00648, P01010 and P00663. The crisp low-scoring pneumonias (P05585, P01997, P04066, P02988) must also not be pushed further down in rank.
- **Otherwise:** I revert it.

```python
# weights_examples_practice_v11.py
# Baseline + change B (kept). Changes A, C, D, E reverted.
# Change F (new): fc weights of the structure channels (conv2 ch 2 rib contrast, ch 6-9 edge
# polarities) multiplied by 1.5; raw bias 9.8 -> 11.3 to compensate.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 1.5                                  # change F: structure channels x 1.5

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 11.3])

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_11.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0176
  fc.bias        (1,)             min +3.3900  max +3.3900  mean +3.3900
PRACTICE PASS 11/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8961 | accuracy 0.7305 | sensitivity 0.6564 | specificity 0.9672
mean P(pneumonia): pneumonia images 0.5836, normal images 0.1445
practice_image_id,label,p_pneumonia
P04496,1,0.4367
P00797,0,0.0332
P04068,1,0.8031
P01662,0,0.0794
P02776,1,0.4428
P01122,0,0.2343
P03122,1,0.2951
P02392,1,0.1258
P05745,1,0.2077
P01314,0,0.0154
P02270,1,0.7098
P03349,1,0.6566
P01274,0,0.0660
P03034,1,0.9640
P02454,1,0.0175
P01235,0,0.3730
P05460,1,0.4148
P05121,1,0.9600
P04431,1,0.1195
P05569,1,0.6540
P02954,1,0.6607
P03116,1,0.9006
P05794,1,0.8448
P02396,1,0.6720
P02034,1,0.8612
P02763,1,0.4900
P01686,0,0.0446
P04081,1,0.2325
P01862,0,0.0831
P02953,1,0.9334
P05374,1,0.9104
P00791,0,0.1709
P04440,1,0.0515
P03413,1,0.7615
P05818,1,0.8307
P03083,1,0.5112
P04067,1,0.5495
P04990,1,0.6721
P01635,0,0.0898
P03634,1,0.8792
P03198,1,0.7705
P03303,1,0.6367
P02896,1,0.5557
P01036,0,0.1875
P02571,1,0.0783
P03637,1,0.6300
P01677,0,0.0275
P03859,1,0.1834
P02569,1,0.8646
P04159,1,0.7531
P02584,1,0.8956
P04290,1,0.8830
P03270,1,0.7634
P02873,1,0.5106
P04072,1,0.3651
P02132,1,0.6428
P05469,1,0.1070
P05028,1,0.8891
P03893,1,0.2020
P05587,1,0.1846
P04607,1,0.4719
P05241,1,0.8149
P00701,0,0.2775
P02267,1,0.7870
P02583,1,0.2939
P00661,0,0.0270
P02888,1,0.3203
P02987,1,0.8571
P01294,0,0.3050
P05793,1,0.8730
P03336,1,0.6415
P05239,1,0.9006
P01211,0,0.0136
P03730,1,0.6391
P03322,1,0.5346
P04339,1,0.6018
P02073,1,0.8110
P04452,1,0.8574
P02679,1,0.7184
P01984,1,0.0609
P03271,1,0.5741
P01883,0,0.0643
P04120,1,0.3332
P05126,1,0.7369
P01922,0,0.0921
P04088,1,0.0394
P01474,0,0.0472
P02169,1,0.8333
P01736,0,0.0696
P01783,0,0.3547
P05717,1,0.9020
P04637,1,0.9087
P01997,1,0.0165
P05106,1,0.7317
P01250,0,0.0268
P05125,1,0.7924
P02952,1,0.8057
P03665,1,0.6597
P01206,0,0.0710
P03725,1,0.7931
P01794,0,0.0464
P00620,0,0.2505
P00856,0,0.1388
P01728,0,0.1113
P04868,1,0.5502
P05517,1,0.3661
P01304,0,0.0347
P01479,0,0.1049
P04778,1,0.8362
P02081,1,0.8826
P03845,1,0.7516
P01279,0,0.1322
P04338,1,0.5213
P01313,0,0.2171
P02038,1,0.6540
P04105,1,0.8604
P03320,1,0.8830
P02268,1,0.9486
P04073,1,0.7826
P03438,1,0.8646
P01404,0,0.3594
P03840,1,0.9292
P05616,1,0.3524
P03372,1,0.8750
P05805,1,0.8315
P02095,1,0.8880
P00753,0,0.0768
P04066,1,0.0230
P03857,1,0.7619
P04341,1,0.2676
P03223,1,0.3087
P00639,0,0.1827
P01483,0,0.2237
P02784,1,0.7970
P04082,1,0.3197
P01821,0,0.1311
P04505,1,0.3975
P02556,1,0.2992
P05029,1,0.9228
P04834,1,0.5726
P04816,1,0.2259
P05304,1,0.8284
P02100,1,0.9474
P04952,1,0.3017
P02842,1,0.3030
P05494,1,0.5371
P02874,1,0.7438
P05737,1,0.8032
P04606,1,0.5906
P04257,1,0.5918
P05634,1,0.8330
P01028,0,0.0851
P04209,1,0.6493
P04815,1,0.4044
P03022,1,0.8124
P03295,1,0.8912
P04497,1,0.8569
P01342,0,0.0850
P03849,1,0.2680
P05209,1,0.9096
P00745,0,0.0486
P01035,0,0.2237
P02561,1,0.4622
P01422,0,0.0392
P02364,1,0.0398
P04938,1,0.4654
P05242,1,0.8598
P03316,1,0.8320
P05548,1,0.5074
P02913,1,0.7106
P03121,1,0.4273
P05030,1,0.9188
P01502,0,0.2392
P01300,0,0.0301
P00663,0,0.4463
P02916,1,0.8965
P05412,1,0.9523
P02645,1,0.8742
P04991,1,0.6684
P04311,1,0.0385
P01819,0,0.0288
P04259,1,0.4916
P02988,1,0.0220
P03856,1,0.4125
P01611,0,0.0586
P00946,0,0.1596
P00770,0,0.0607
P05612,1,0.6599
P05243,1,0.9422
P01258,0,0.0725
P04127,1,0.6280
P04968,1,0.8239
P05585,1,0.0029
P02181,1,0.5754
P05160,1,0.3814
P00954,0,0.3200
P03245,1,0.2796
P01013,0,0.2579
P04125,1,0.5664
P02369,1,0.1905
P03638,1,0.6165
P02384,1,0.0824
P05518,1,0.8691
P03848,1,0.0323
P02026,1,0.6207
P03196,1,0.5842
P04070,1,0.4079
P03779,1,0.0529
P01690,0,0.0151
P00803,0,0.0768
P04064,1,0.5518
P05128,1,0.7444
P04951,1,0.2590
P02570,1,0.2224
P04157,1,0.9342
P04279,1,0.8176
P05059,1,0.1574
P01681,0,0.0439
P01403,0,0.1825
P01615,0,0.0188
P02898,1,0.5264
P01010,0,0.5810
P04953,1,0.5854
P02619,1,0.1843
P05554,1,0.7764
P04779,1,0.2366
P02917,1,0.0531
P03669,1,0.9699
P03636,1,0.9178
P02680,1,0.7927
P03371,1,0.8828
P04069,1,0.7669
P03728,1,0.6956
P01660,0,0.0906
P00863,0,0.1073
P04435,1,0.4636
P05245,1,0.7511
P04210,1,0.3765
P03023,1,0.7387
P03847,1,0.5553
P05583,1,0.2430
P02074,1,0.6457
P04207,1,0.6803
P02644,1,0.7492
P01117,0,0.2169
P02512,1,0.7068
P04448,1,0.3991
P02965,1,0.1314
P04233,1,0.5410
P00648,0,0.5611
P05819,1,0.3474
P03453,1,0.8606
P03726,1,0.6290
P04608,1,0.2393
P04280,1,0.6107
P05210,1,0.4154

## FABLE52 (turn 11)

**PRACTICE PASS 12**

This file is pass 11 with one difference: the raw bias goes from 11.3 to 13.3. Every other weight is identical, so the ranking of images is unchanged. It is a confirmation run of change F on batch 3.

**Result of pass 11 (change F, structure channels × 1.5): kept provisionally**

| Batch 2 | Weights | AUROC | Sens. | Spec. | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 5 | B | 0.8854 | 0.763 | 0.871 | 0.673 / 0.284 |
| Pass 8 | B + D | 0.8815 | 0.760 | 0.883 | 0.660 / 0.281 |
| Pass 11 | B + F | 0.8961 | 0.656 | 0.967 | 0.584 / 0.145 |

- **Headline:** +0.011 over pass 5 (228 shared images) and +0.015 over pass 8 (242 shared). This is the first change to clear the 0.01 bar I set after pass 10, but only just.
- **Composition favours pass 11:** against pass 8, four normals left (baseline-type scores 0.60, 0.49, 0.43, 0.08) and five mostly easy ones came in (0.42, 0.20, 0.17, 0.11, 0.06 under pass 1 weights). Part of the gain is this swap. I have not computed AUROC on the shared images only.
- **Paired hand check, in logits:** I compared images that scored 0.50–0.72 in pass 5.
  - Seven normals fell by 0.45–0.83, mean about 0.68 (for example P01294 0.501 → 0.305, P01404 0.539 → 0.359).
  - Fifteen pneumonias fell by 0.02–0.70, mean about 0.50 (for example P04339 0.664 → 0.602, P04067 0.653 → 0.550).
  - So normals moved down more than pneumonias, by roughly 0.2 logit. That is the designed direction, but the effect is small.
- **The two worst normals did not clearly separate:** P01010 fell 0.45 logit and P00648 fell 0.65, about the same as the mid-range pneumonias. They are still the highest-scoring normals (0.581 and 0.561).
- **Crisp pneumonias:** they fell 1.1–1.5 logits, as much as the easiest normals. P05585 is now at 0.003. Their rank barely changed because they were already at the bottom (P02988 had five shared normals below it and now has three; P01997 went from one to two). F makes these misses more confident and does nothing to rescue them.
- **Bias:** my compensation of 1.5 raw was far too small. Scores near the boundary fell by about 0.6 logit, which is 2.0 raw units at scale 0.3. I raise the raw bias to 13.3 to restore the pass 5 operating point. This does not affect AUROC.

F has a small real effect in the right direction, mixed with a favourable image swap. One batch is not enough, so I confirm before building on it.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1–3 | 1, 2, 3 | baseline | 0.8727, 0.8792, 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted, no effect |
| 5, 6 | 2, 3 | B (exposure reference −1.5) | 0.8854, 0.8557 | kept on design grounds; gain unproven |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | reverted, neutral |
| 8 | 2 | B + D (fine detail off) | 0.8815 | reverted |
| 9 | 3 | B + E (haze weight 3.0) | 0.8567 | reverted, no effect |
| 10 | 1 | B | 0.8602 | reference run |
| 11 | 2 | B + F (structure × 1.5) | 0.8961 | kept provisionally |

**How I will judge this pass**

- **References:** this pass shares 242 images with pass 9 (B + E, 0.8567) and 228 with pass 6 (B, 0.8557). E was neutral on AUROC, so both are usable, but neither is a clean pair.
- **AUROC rule:** F is confirmed only if AUROC is about 0.01 or more above 0.856. A smaller difference counts as no evidence.
- **Paired test:** after allowing for the uniform +0.6 logit bias shift, batch 3's mid-range normals must fall relative to its mid-range pneumonias, as they did on batch 2. I will also check whether the worst normals (P01508, P01198, P01467, P01941, P01005) move at all.
- **If it fails:** I revert F and treat pass 11 as a composition effect.
- **If it passes:** pass 13 runs the same file on batch 1 against pass 10 (B alone, 242 shared), which is the cleanest paired test available.

```python
# weights_examples_practice_v12.py
# Baseline + change B + change F (structure channels x 1.5), as in v11.
# Only difference from v11: raw bias 11.3 -> 13.3 (re-centres the operating point; ranking unchanged).
# Confirmation run of change F on the third practice batch.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 1.5                                  # change F: structure channels x 1.5

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 13.3])                    # bias re-centred after change F

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_12.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0176
  fc.bias        (1,)             min +3.9900  max +3.9900  mean +3.9900
PRACTICE PASS 12/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8790 | accuracy 0.8047 | sensitivity 0.8152 | specificity 0.7778
mean P(pneumonia): pneumonia images 0.7155, normal images 0.2874
practice_image_id,label,p_pneumonia
P00654,0,0.4547
P01522,0,0.0542
P04445,1,0.9547
P03663,1,0.9549
P01490,0,0.5720
P05207,1,0.1880
P03114,1,0.7531
P05251,1,0.8910
P00747,0,0.3758
P05356,1,0.9111
P03729,1,0.2684
P02494,1,0.9823
P02532,1,0.9042
P03781,1,0.8938
P02407,1,0.9792
P03370,1,0.6515
P05635,1,0.7310
P02509,1,0.1519
P03350,1,0.9495
P02076,1,0.7253
P05810,0,0.6878
P02778,1,0.7493
P03458,1,0.9351
P03068,1,0.7612
P01396,0,0.0221
P01145,0,0.2514
P05774,1,0.7498
P00695,0,0.3270
P04080,1,0.1886
P03662,1,0.8537
P05718,1,0.8033
P05642,1,0.7481
P01675,0,0.0540
P05740,1,0.2459
P02182,1,0.7711
P03115,1,0.6660
P04160,1,0.8672
P04387,1,0.7012
P03495,1,0.8605
P04430,1,0.7499
P04489,1,0.8753
P01928,0,0.0497
P01903,0,0.0076
P01685,0,0.0527
P01303,0,0.0855
P00718,0,0.4963
P04427,1,0.2555
P02816,1,0.6963
P03855,1,0.5539
P04071,1,0.8310
P05166,1,0.8169
P03272,1,0.8191
P04488,1,0.9400
P01236,0,0.2812
P03393,1,0.9472
P01170,0,0.0538
P05056,1,0.8307
P05224,1,0.9262
P03318,1,0.9457
P04446,1,0.7292
P04444,1,0.7769
P05380,1,0.9442
P02781,1,0.9483
P03016,1,0.7563
P01059,0,0.0467
P04123,1,0.0707
P04091,1,0.8279
P02914,1,0.9323
P02079,1,0.5538
P05525,1,0.5567
P01550,0,0.2562
P02550,1,0.7083
P00768,0,0.0498
P01373,0,0.2862
P04090,1,0.9412
P04910,1,0.6731
P05725,1,0.8328
P01769,0,0.0220
P01692,0,0.1035
P02955,1,0.8636
P03086,1,0.8981
P04502,1,0.9509
P05167,1,0.1691
P05107,1,0.8491
P05804,1,0.7478
P01867,0,0.5384
P01498,0,0.0983
P03631,1,0.9095
P05032,1,0.5966
P02358,1,0.8377
P05225,1,0.8966
P02551,1,0.7526
P05580,1,0.9369
P05058,1,0.9160
P02164,1,0.0827
P00789,0,0.0445
P01198,0,0.7867
P00854,0,0.6775
P02915,1,0.9056
P01021,0,0.1079
P05641,1,0.8895
P01962,1,0.8235
P03373,1,0.9020
P04491,1,0.7688
P03222,1,0.7597
P02558,1,0.4730
P01111,0,0.6838
P03199,1,0.7625
P04340,1,0.4696
P04482,1,0.7129
P04310,1,0.8161
P05120,1,0.9058
P05027,1,0.8793
P05653,1,0.2891
P02068,1,0.6301
P04292,1,0.9289
P04988,1,0.8782
P03351,1,0.9098
P01508,0,0.8567
P02037,1,0.8889
P05252,1,0.9599
P05031,1,0.2164
P05159,1,0.5629
P05421,1,0.9188
P02178,1,0.6822
P01046,0,0.2538
P00749,0,0.1428
P03117,1,0.5173
P02067,1,0.9459
P01461,0,0.4470
P02972,1,0.9792
P01334,0,0.2649
P01689,0,0.3928
P01998,1,0.7830
P03454,1,0.5311
P04426,1,0.0845
P02476,1,0.8649
P05060,1,0.3649
P04500,1,0.9412
P04869,1,0.7544
P04208,1,0.2871
P02548,1,0.2886
P03780,1,0.2527
P02796,1,0.6997
P01399,0,0.1197
P04089,1,0.8694
P02131,1,0.1006
P04504,1,0.8850
P03542,1,0.7886
P01382,0,0.7031
P03727,1,0.7650
P00751,0,0.3794
P01326,0,0.0987
P01566,0,0.1480
P01603,0,0.0326
P04232,1,0.9415
P04837,1,0.9020
P03670,1,0.9668
P04603,1,0.8607
P01512,0,0.1369
P02365,1,0.1334
P02782,1,0.7033
P05270,1,0.7840
P02271,1,0.9525
P03635,1,0.7126
P03305,1,0.9240
P04623,1,0.5748
P00734,0,0.1902
P02798,1,0.8580
P02557,1,0.1451
P02398,1,0.3241
P02101,1,0.8499
P01238,0,0.0354
P04124,1,0.8378
P04946,1,0.3700
P02508,1,0.9851
P02540,1,0.9401
P04498,1,0.7706
P05537,1,0.9496
P03534,1,0.7206
P01817,0,0.1442
P03048,1,0.6213
P05823,1,0.5383
P05739,1,0.9719
P02477,1,0.2414
P05555,1,0.5545
P01804,0,0.1662
P00776,0,0.5739
P01141,0,0.1678
P02631,1,0.4355
P00684,0,0.0058
P00853,0,0.6611
P01176,0,0.0583
P00798,0,0.5900
P01005,0,0.7089
P00840,0,0.2586
P03315,1,0.9815
P04436,1,0.8623
P02027,1,0.6859
P01564,0,0.6449
P04503,1,0.9803
P01402,0,0.2783
P04450,1,0.9075
P01254,0,0.4431
P03087,1,0.9284
P01467,0,0.8476
P00748,0,0.1073
P05165,1,0.0997
P04429,1,0.8276
P03047,1,0.7197
P04119,1,0.3925
P03120,1,0.6036
P01971,1,0.9140
P03035,1,0.3495
P04428,1,0.7792
P04639,1,0.5431
P03129,1,0.7726
P02553,1,0.7625
P02360,1,0.7118
P04622,1,0.2791
P01941,0,0.8429
P01243,0,0.0697
P05673,1,0.8934
P05584,1,0.7548
P01698,0,0.1756
P04487,1,0.7900
P02620,1,0.5518
P04434,1,0.9097
P03069,1,0.4510
P02124,1,0.9662
P05055,1,0.7431
P01542,0,0.0513
P01800,0,0.2275
P01471,0,0.3363
P05615,1,0.9242
P00857,0,0.1857
P02783,1,0.7621
P01973,1,0.7273
P01171,0,0.1078
P04937,1,0.9381
P04439,1,0.4896
P04777,1,0.9275
P03243,1,0.2783
P01218,0,0.0678
P01150,0,0.1129
P03374,1,0.9206
P01390,0,0.3360
P02552,1,0.8471
P00977,0,0.5981
P02779,1,0.2834
P02361,1,0.0512
P05590,1,0.9206
P03516,1,0.9662
P00852,0,0.1955
P04833,1,0.7708
P03180,1,0.8403

## FABLE52 (turn 12)

**PRACTICE PASS 13**

This file is identical to pass 12 (baseline + B + F, raw bias 13.3); only the name and header comment differ. It is the batch 1 run I committed to in pass 12 if F passed on batch 3.

**Result of pass 12 (change F on batch 3): confirmed by the rule I set, with one clear limit**

| Batch 3 | Weights | AUROC | Sens. | Spec. | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 6 | B | 0.8557 | 0.810 | 0.736 | 0.685 / 0.329 |
| Pass 9 | B + E | 0.8567 | 0.754 | 0.781 | 0.653 / 0.278 |
| Pass 12 | B + F | 0.8790 | 0.815 | 0.778 | 0.716 / 0.287 |

- **Headline:** +0.022 over both references, which clears the 0.01 bar.
- **Composition favours pass 12 again:** against pass 9, three low-scoring pneumonias left (0.06, 0.10, 0.26) and two came in (0.19, 0.27). Two high normals left (0.66, 0.56) and one came in (0.57). I have not computed AUROC on the shared images only, so part of the +0.022 is this swap.
- **Paired hand check against pass 6, in logits:** the bias rose by 1.05 logit, so I compare movements between groups, not their absolute size.
  - About 30 pneumonias that scored 0.40–0.72 moved by −0.25 to +0.48, mean about +0.07.
  - Fifteen normals in the same range moved by −0.25 to +0.07, mean about −0.13.
  - So mid-range normals fell about 0.2 logit relative to mid-range pneumonias, the same size and direction as on batch 2.
- **The worst normals got worse:** P01508 0.829 → 0.857, P01467 0.791 → 0.848 and P01941 0.795 → 0.843 rose by 0.2–0.4 logit, more than the typical pneumonia. P01198 and P01005 barely moved. These films must have weak rib and edge contrast, so F cannot help them.
- **Crisp pneumonias:** they fell about 0.5 logit (P04123 0.117 → 0.071, P02361 0.080 → 0.051). The easiest normals fell by 0.6–1.0, so their rank at the bottom is about unchanged, but these misses are still misses.
- **Bias:** sensitivity and specificity are back near the pass 6 operating point, so 13.3 stays.

F improves the ordering of the mid-range films on two batches. It does nothing for either group of hard cases.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1–3 | 1, 2, 3 | baseline | 0.8727, 0.8792, 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted, no effect |
| 5, 6 | 2, 3 | B (exposure reference −1.5) | 0.8854, 0.8557 | kept on design grounds; gain unproven |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | reverted, neutral |
| 8 | 2 | B + D (fine detail off) | 0.8815 | reverted |
| 9 | 3 | B + E (haze weight 3.0) | 0.8567 | reverted, no effect |
| 10 | 1 | B | 0.8602 | reference run |
| 11 | 2 | B + F (structure × 1.5) | 0.8961 | kept provisionally |
| 12 | 3 | B + F, bias re-centred | 0.8790 | F confirmed on a second batch |

**How I will judge this pass**

- **Reference:** pass 10 (B alone, AUROC 0.8602), which shares 242 of the 256 images.
- **The swap, stated in advance:** the 14 incoming images scored as follows under B in pass 6, and the 14 outgoing ones as follows in pass 10.
  - Normals in: 0.69, 0.66, 0.19, 0.18, 0.10. Normals out: 0.73, 0.45, 0.39, 0.16, 0.14. These are about even.
  - Low-scoring pneumonias in: 0.07, 0.13, 0.33. Out: 0.07.
  - So the swap is slightly against this pass.
- **AUROC rule:** F is confirmed on all three batches if AUROC is about 0.87 or higher. If it is below 0.8602, I will reconsider F despite passes 11 and 12.
- **In between:** I decide on the paired test, which is whether mid-range normals fall relative to mid-range pneumonias on the shared images.
- **Bias check:** I will also see whether 13.3 gives a balanced operating point on this batch.

**What comes next if F holds**

I would test a stronger structure weighting (× 2.0) once, against these three F runs. The risk is already visible: it pushes the crisp pneumonias and the weak-edged normals further the wrong way.

```python
# weights_examples_practice_v13.py
# Identical weights to v12: baseline + change B (exposure reference -1.5) + change F (structure
# channels x 1.5), raw bias 13.3. Changes A, C, D, E reverted.
# Confirmation run of change F on batch 1 (paired reference: pass 10, B alone).
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 1.5                                  # change F: structure channels x 1.5

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 13.3])                    # bias re-centred after change F

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_13.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0176
  fc.bias        (1,)             min +3.9900  max +3.9900  mean +3.9900
PRACTICE PASS 13/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8730 | accuracy 0.7773 | sensitivity 0.7801 | specificity 0.7692
mean P(pneumonia): pneumonia images 0.6928, normal images 0.2962
practice_image_id,label,p_pneumonia
P02897,1,0.0503
P02455,1,0.4988
P03892,1,0.7352
P04388,1,0.9462
P00874,0,0.1650
P05558,1,0.7467
P01454,0,0.6552
P00761,0,0.6738
P01805,0,0.1532
P03668,1,0.2838
P04104,1,0.8700
P05129,1,0.7975
P01586,0,0.0492
P02208,1,0.0878
P05407,1,0.5911
P04336,1,0.6492
P04337,1,0.6619
P04950,1,0.7268
P05244,1,0.9836
P02391,1,0.9645
P02549,1,0.2492
P03353,1,0.9287
P01558,0,0.5831
P05054,1,0.9152
P01773,0,0.4112
P01257,0,0.5329
P03633,1,0.7926
P03383,1,0.9197
P05368,1,0.3011
P01379,0,0.2981
P01110,0,0.0820
P04289,1,0.3583
P05155,1,0.7681
P05776,1,0.3858
P01743,0,0.5580
P01190,0,0.4672
P04389,1,0.8773
P03861,1,0.9322
P05338,1,0.6023
P02740,1,0.6200
P03241,1,0.6897
P04605,1,0.3255
P03783,1,0.2742
P01107,0,0.3758
P04604,1,0.6101
P05699,1,0.2421
P02496,1,0.0963
P05502,1,0.8948
P00678,0,0.1045
P03021,1,0.6334
P05357,1,0.5423
P05746,1,0.9625
P01914,0,0.5031
P04908,1,0.7834
P04433,1,0.9361
P05168,1,0.7732
P03118,1,0.6318
P03891,1,0.6744
P02974,1,0.2676
P00698,0,0.5863
P01548,0,0.7337
P03352,1,0.7396
P05696,1,0.6104
P02353,1,0.0812
P01763,0,0.1571
P02163,1,0.7930
P00775,0,0.2134
P02179,1,0.7510
P05811,0,0.3314
P04437,1,0.4355
P01654,0,0.1741
P02053,1,0.8155
P03514,1,0.8281
P03434,1,0.9726
P01287,0,0.3468
P03126,1,0.5139
P01915,0,0.2740
P05775,1,0.3751
P05570,1,0.7915
P05057,1,0.4116
P00760,0,0.1666
P04940,1,0.7612
P04256,1,0.5394
P04906,1,0.6855
P03664,1,0.7921
P04954,1,0.2992
P04078,1,0.9804
P05269,1,0.8115
P00952,0,0.0383
P05809,0,0.6095
P04939,1,0.6163
P04495,1,0.8646
P05821,1,0.9575
P01172,0,0.1391
P03015,1,0.8156
P00821,0,0.0796
P01401,0,0.2947
P03024,1,0.8226
P05105,1,0.7709
P01118,0,0.1554
P03846,1,0.8229
P00665,0,0.0526
P05240,1,0.9908
P02183,1,0.9727
P03027,1,0.8759
P01570,0,0.8213
P02533,1,0.4950
P04609,1,0.8755
P04970,1,0.8290
P03860,1,0.2129
P04499,1,0.9519
P03304,1,0.9167
P02531,1,0.1925
P04468,1,0.4992
P02397,1,0.7708
P01128,0,0.2362
P00628,0,0.0453
P02682,1,0.6431
P03858,1,0.5575
P03894,1,0.8261
P05130,1,0.7294
P02273,1,0.9161
P03242,1,0.7235
P04835,1,0.9231
P04814,1,0.7862
P04432,1,0.8403
P03028,1,0.9699
P05226,1,0.9620
P05127,1,0.5616
P04079,1,0.9814
P04955,1,0.2358
P02180,1,0.3487
P04501,1,0.7641
P02504,1,0.6336
P02300,1,0.7277
P04836,1,0.0544
P02743,1,0.5974
P03244,1,0.4762
P04126,1,0.5237
P04443,1,0.4038
P05516,1,0.3700
P03025,1,0.9118
P01360,0,0.0551
P03317,1,0.5177
P02339,1,0.8415
P02973,1,0.8340
P04947,1,0.3732
P00729,0,0.1742
P01931,0,0.3263
P03355,1,0.6890
P04447,1,0.9207
P02554,1,0.9532
P04451,1,0.0977
P03036,1,0.6859
P00862,0,0.0654
P02408,1,0.6686
P05672,1,0.9103
P05738,1,0.9381
P05369,1,0.9754
P03319,1,0.9334
P00816,0,0.1833
P01533,0,0.5730
P01735,0,0.1235
P03639,1,0.9136
P05586,1,0.9680
P00679,0,0.1968
P04490,1,0.9091
P01047,0,0.5806
P02052,1,0.2972
P03026,1,0.7407
P02191,1,0.9907
P05208,1,0.9839
P02797,1,0.8340
P03782,1,0.6304
P00638,0,0.0664
P05808,0,0.8556
P04904,1,0.7036
P02152,1,0.9589
P01972,1,0.9117
P03839,1,0.8204
P03632,1,0.9690
P04483,1,0.6040
P02362,1,0.6353
P02368,1,0.8677
P05807,1,0.9383
P03072,1,0.2049
P03181,1,0.3029
P02272,1,0.9485
P05358,1,0.8880
P01963,1,0.8949
P02207,1,0.6767
P04467,1,0.7081
P02911,1,0.8319
P01109,0,0.1085
P00861,0,0.3715
P03354,1,0.5932
P02033,1,0.3139
P01381,0,0.0093
P00802,0,0.0759
P03294,1,0.9114
P00858,0,0.2194
P04936,1,0.9551
P02777,1,0.8888
P02555,1,0.9368
P02185,1,0.8296
P02080,1,0.5292
P01678,0,0.5661
P01119,0,0.2887
P01032,0,0.2163
P04867,1,0.8174
P00866,0,0.1411
P03929,1,0.2147
P04602,1,0.8381
P03392,1,0.8427
P04128,1,0.5070
P04438,1,0.9005
P05806,1,0.8306
P03269,1,0.6933
P05654,1,0.6763
P05161,1,0.7692
P01388,0,0.0949
P00687,0,0.4544
P01658,0,0.1367
P04907,1,0.9508
P02383,1,0.3726
P02630,1,0.2082
P02752,1,0.8066
P03017,1,0.9047
P01252,0,0.2694
P04309,1,0.3248
P04909,1,0.9352
P01801,0,0.3091
P05408,1,0.9422
P05318,1,0.2462
P03263,1,0.7639
P04260,1,0.7638
P02912,1,0.9722
P04638,1,0.2095
P04158,1,0.6196
P00728,0,0.1563
P04989,1,0.8069
P04449,1,0.6213
P04258,1,0.3824
P03014,1,0.8551
P02681,1,0.8668
P05422,1,0.3645
P02359,1,0.9381
P01707,0,0.4480
P01856,0,0.0089
P05773,1,0.9591
P01978,1,0.9638
P00855,0,0.5322
P04621,1,0.8214
P01023,0,0.1022
P01126,0,0.4731
P03013,1,0.9246

## FABLE52 (turn 13)

**PRACTICE PASS 14**

**Result of pass 13 (change F on batch 1): confirmed on the third batch**

| Batch 1 | Weights | AUROC | Sens. | Spec. | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 10 | B | 0.8602 | 0.780 | 0.769 | 0.679 / 0.337 |
| Pass 13 | B + F | 0.8730 | 0.780 | 0.769 | 0.693 / 0.296 |

- **Headline:** +0.013 on 242 shared images, which meets the "about 0.87 or higher" rule I set in advance. The image swap was slightly against this pass, as I had worked out beforehand.
- **Paired hand check, in logits:** I compared images that scored 0.46–0.70 in pass 10.
  - Fourteen normals all fell, by 0.04–0.23, mean about −0.12 (for example P01914 0.561 → 0.503, P01257 0.576 → 0.533).
  - Twenty-two pneumonias moved by −0.20 to +0.59, mean about +0.13 (for example P04336 0.572 → 0.649, P04501 0.641 → 0.764). A few fell, such as P02533 0.546 → 0.495.
  - So mid-range normals dropped about 0.25 logit relative to mid-range pneumonias, the same as on batches 2 and 3.
- **Worst normals unchanged or worse:** P05808 0.824 → 0.856, P01570 0.809 → 0.821, P01548 0.746 → 0.734.
- **Crisp pneumonias slightly worse:** P02353 0.119 → 0.081, P04836 0.088 → 0.054, P02496 0.137 → 0.096.
- **Bias:** sensitivity and specificity match pass 10 exactly, so 13.3 is the right compensation for F.

F is kept. It gives a consistent gain in the ordering of the mid-range films on all three batches, of roughly +0.01 to +0.02 AUROC once the image swaps are allowed for. Both groups of hard cases remain unsolved.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1–3 | 1, 2, 3 | baseline | 0.8727, 0.8792, 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted, no effect |
| 5, 6 | 2, 3 | B (exposure reference −1.5) | 0.8854, 0.8557 | kept on design grounds; gain unproven |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | reverted, neutral |
| 8 | 2 | B + D (fine detail off) | 0.8815 | reverted |
| 9 | 3 | B + E (haze weight 3.0) | 0.8567 | reverted, no effect |
| 10 | 1 | B | 0.8602 | reference run |
| 11, 12, 13 | 2, 3, 1 | B + F (structure × 1.5) | 0.8961, 0.8790, 0.8730 | F kept |

**The one change in this pass (change G): structure channels × 2.0 instead of × 1.5**

- **What:** the rib-contrast channel (conv2 channel 2) goes from −0.9 to −1.2 per lung-zone cell, and the four edge-polarity channels (6–9) from −0.6 to −0.8.
- **Why:** F helped on all three batches, so the original structure weights were too low relative to the brightness group. This is the single further step in the same direction that I said I would test.
- **Risk:** it is already visible in the data. Each step pushes the weak-edged normals up and the crisp pneumonias down. The gain from F came only from the mid-range films, and I expect that gain to shrink while the costs keep growing.
- **Bias:** F needed 3.5 raw units of compensation for a 0.5 increase in the multiplier, so I add the same again. The raw bias goes from 13.3 to 16.8. This does not affect AUROC.

**How I will judge it**

- **Reference:** pass 11 (B + F, AUROC 0.8961), which shares 242 of the 256 images.
- **The swap, stated in advance:**
  - Normals out: P00648 (0.56 under F, a hard one) and P01117 (0.22).
  - Normals in: P01950 (0.73 under B, hard), P00746 (0.45), P01543 (0.39), and two easy ones.
  - Low-scoring pneumonias out: 0.13, 0.24, 0.35, 0.40. In: 0.07, 0.36.
  - Overall the swap is roughly even.
- **AUROC rule:** I keep G only if AUROC is about 0.906 or higher, which is 0.01 above the reference.
- **Paired test:** mid-range normals must also fall further relative to mid-range pneumonias. Pass 11 used raw bias 11.3, so I will first subtract the uniform shift of 0.3 × 5.5 = 1.65 logit.
- **Hard cases:** the worst shared normal (P01010) and the crisp pneumonias (P05585, P01997, P04066, P02988) must not lose further rank.
- **Otherwise:** I return to × 1.5 and stop adjusting this group.

```python
# weights_examples_practice_v14.py
# Baseline + change B (exposure reference -1.5) + change F (structure channels x 1.5, kept).
# Change G (new): structure multiplier 1.5 -> 2.0; raw bias 13.3 -> 16.8 to compensate.
# Changes A, C, D, E reverted.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 2.0                                  # change G: structure channels x 2.0 (F was 1.5)

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 16.8])                    # bias compensated for change G

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_14.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0214
  fc.bias        (1,)             min +5.0400  max +5.0400  mean +5.0400
PRACTICE PASS 14/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8914 | accuracy 0.8008 | sensitivity 0.7500 | specificity 0.9531
mean P(pneumonia): pneumonia images 0.6926, normal images 0.1855
practice_image_id,label,p_pneumonia
P03533,1,0.9217
P04969,1,0.6782
P01513,0,0.0975
P01950,0,0.8220
P05442,1,0.2580
P05026,1,0.9244
P01444,0,0.0922
P02184,1,0.9137
P03182,1,0.8011
P05375,1,0.8745
P01543,0,0.3315
P02503,1,0.0387
P00746,0,0.3031
P04905,1,0.8274
P04496,1,0.5560
P00797,0,0.0338
P04068,1,0.9185
P01662,0,0.1025
P02776,1,0.5494
P01122,0,0.3156
P03122,1,0.3833
P02392,1,0.1461
P05745,1,0.2628
P01314,0,0.0140
P02270,1,0.8519
P03349,1,0.7983
P01274,0,0.0823
P03034,1,0.9900
P02454,1,0.0146
P01235,0,0.4842
P05460,1,0.5678
P05121,1,0.9891
P04431,1,0.1487
P05569,1,0.8075
P02954,1,0.8311
P03116,1,0.9636
P05794,1,0.9281
P02396,1,0.8214
P02034,1,0.9436
P02763,1,0.6619
P01686,0,0.0535
P04081,1,0.3750
P01862,0,0.0966
P02953,1,0.9779
P05374,1,0.9672
P00791,0,0.1993
P04440,1,0.0462
P03413,1,0.8896
P05818,1,0.9285
P03083,1,0.6506
P04067,1,0.7239
P04990,1,0.8333
P01635,0,0.1108
P03634,1,0.9544
P03198,1,0.8851
P03303,1,0.7912
P02896,1,0.7231
P01036,0,0.2398
P02571,1,0.0918
P03637,1,0.7995
P01677,0,0.0312
P03859,1,0.2546
P02569,1,0.9403
P04159,1,0.8819
P02584,1,0.9581
P04290,1,0.9572
P03270,1,0.8795
P02873,1,0.6692
P04072,1,0.5625
P02132,1,0.7862
P05469,1,0.1238
P05028,1,0.9594
P03893,1,0.2716
P05587,1,0.2742
P04607,1,0.6381
P05241,1,0.9123
P00701,0,0.3632
P02267,1,0.8994
P02583,1,0.3990
P00661,0,0.0305
P02888,1,0.4357
P02987,1,0.9424
P01294,0,0.3889
P05793,1,0.9515
P03336,1,0.7779
P05239,1,0.9635
P01211,0,0.0121
P03730,1,0.8524
P03322,1,0.7025
P04339,1,0.7935
P02073,1,0.9075
P04452,1,0.9453
P02679,1,0.8478
P01984,1,0.0784
P03271,1,0.7071
P01883,0,0.0872
P04120,1,0.4737
P05126,1,0.8691
P01922,0,0.1269
P04088,1,0.0466
P01474,0,0.0554
P02169,1,0.9248
P01736,0,0.0755
P01783,0,0.4678
P05717,1,0.9641
P04637,1,0.9667
P01997,1,0.0172
P05106,1,0.8579
P01250,0,0.0304
P05125,1,0.9094
P02952,1,0.9143
P03665,1,0.8061
P01206,0,0.0778
P03725,1,0.9110
P01794,0,0.0555
P00620,0,0.3239
P00856,0,0.1757
P01728,0,0.1121
P04868,1,0.7053
P05517,1,0.4972
P01304,0,0.0417
P01479,0,0.1225
P04778,1,0.9296
P02081,1,0.9572
P03845,1,0.9030
P01279,0,0.1473
P04338,1,0.7222
P01313,0,0.3030
P02038,1,0.7965
P04105,1,0.9468
P03320,1,0.9545
P02268,1,0.9822
P04073,1,0.9040
P03438,1,0.9466
P01404,0,0.4725
P03840,1,0.9773
P05616,1,0.4732
P03372,1,0.9567
P05805,1,0.9282
P02095,1,0.9569
P00753,0,0.0737
P04066,1,0.0246
P03857,1,0.8966
P04341,1,0.3443
P03223,1,0.4105
P00639,0,0.2358
P01483,0,0.2865
P02784,1,0.9099
P04082,1,0.4484
P01821,0,0.1609
P04505,1,0.5451
P02556,1,0.3810
P05029,1,0.9748
P04834,1,0.7424
P04816,1,0.3198
P05304,1,0.9400
P02100,1,0.9835
P04952,1,0.4116
P02842,1,0.4036
P05494,1,0.7390
P02874,1,0.8728
P05737,1,0.9118
P04606,1,0.7527
P04257,1,0.7491
P05634,1,0.9320
P01028,0,0.1093
P04209,1,0.7881
P04815,1,0.6330
P03022,1,0.9205
P03295,1,0.9589
P04497,1,0.9423
P01342,0,0.1045
P03849,1,0.3946
P05209,1,0.9638
P00745,0,0.0539
P01035,0,0.2978
P02561,1,0.5999
P01422,0,0.0496
P02364,1,0.0400
P04938,1,0.6689
P05242,1,0.9433
P03316,1,0.9292
P05548,1,0.6635
P02913,1,0.8560
P03121,1,0.5940
P05030,1,0.9711
P01502,0,0.3347
P01300,0,0.0358
P00663,0,0.5794
P02916,1,0.9621
P05412,1,0.9857
P02645,1,0.9512
P04991,1,0.8155
P04311,1,0.0493
P01819,0,0.0305
P04259,1,0.6484
P02988,1,0.0201
P03856,1,0.5838
P01611,0,0.0716
P00946,0,0.2011
P00770,0,0.0743
P05612,1,0.8069
P05243,1,0.9808
P01258,0,0.0901
P04127,1,0.7968
P04968,1,0.9258
P05585,1,0.0022
P02181,1,0.7281
P05160,1,0.5178
P00954,0,0.4281
P03245,1,0.3704
P01013,0,0.3562
P04125,1,0.7350
P02369,1,0.2973
P03638,1,0.8215
P02384,1,0.0902
P05518,1,0.9490
P03848,1,0.0311
P02026,1,0.7734
P03196,1,0.7243
P04070,1,0.6396
P03779,1,0.0605
P01690,0,0.0135
P00803,0,0.0942
P04064,1,0.7080
P05128,1,0.8670
P04951,1,0.3746
P02570,1,0.2841
P04157,1,0.9796
P04279,1,0.9103
P05059,1,0.2341
P01681,0,0.0560
P01403,0,0.2358
P01615,0,0.0219
P02898,1,0.6940
P01010,0,0.7466
P04953,1,0.7454
P02619,1,0.2753
P05554,1,0.8920
P04779,1,0.3120
P02917,1,0.0543
P03669,1,0.9917
P03636,1,0.9723
P02680,1,0.8993
P03371,1,0.9557
P04069,1,0.8905
P03728,1,0.8550
P01660,0,0.1091
P00863,0,0.1421
P04435,1,0.6764
P05245,1,0.8643
P04210,1,0.4989
P03023,1,0.8740
P03847,1,0.7257
P05583,1,0.3359
P02074,1,0.7952

## FABLE52 (turn 14)

**PRACTICE PASS 15**

**Result of pass 14 (change G, structure × 2.0): reverted to × 1.5**

| Batch 2 | Weights | AUROC | Sens. | Spec. | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 11 | B + F (× 1.5) | 0.8961 | 0.656 | 0.967 | 0.584 / 0.145 |
| Pass 14 | B + G (× 2.0) | 0.8914 | 0.750 | 0.953 | 0.693 / 0.186 |

- **Headline:** −0.005 on 242 shared images. My rule was to keep G only at about 0.906 or higher, so G fails.
- **The swap was worse for this pass than I predicted:** I called it "roughly even". The incoming normal P01950 scored 0.82 and the incoming pneumonia P02503 scored 0.04, which outweigh what left. A rough hand estimate puts the swap at about −0.005, the size of the whole drop. I have not computed AUROC on the shared images only, so G's real effect is probably near zero, not negative.
- **Paired hand check, in logits (uniform bias shift is +1.65):**
  - Twelve mid-range pneumonias rose by 0.43–0.93, mean about +0.68 (for example P04339 0.602 → 0.794, P04072 0.365 → 0.563).
  - Seven mid-range normals rose by 0.37–0.54, mean about +0.45 (for example P01294 0.305 → 0.389, P01404 0.359 → 0.473).
  - So mid-range normals again fell about 0.2 logit relative to mid-range pneumonias. That part of my test passed.
- **Hard cases:**
  - The worst shared normal, P01010, rose by 0.75 logit (0.581 → 0.747), which is more than the typical pneumonia.
  - The crisp pneumonias moved by about zero (P05585 0.0029 → 0.0022, P01997 0.0165 → 0.0172, P02988 0.0220 → 0.0201).
  - The easiest normals rose by 0.0–0.13, so the crisp pneumonias lost a little rank at the bottom.
- **Decision:** the mid-range ordering still improves, but AUROC does not, and the confidently wrong cases become more extreme. By the rule I set, I return to × 1.5 and stop adjusting this group.

**Summary of passes so far**

| Pass | Batch | Weights | AUROC | Decision |
|---|---|---|---|---|
| 1–3 | 1, 2, 3 | baseline | 0.8727, 0.8792, 0.8432 | — |
| 4 | 1 | A (dark channel off in outer columns) | 0.8718 | reverted, no effect |
| 5, 6 | 2, 3 | B (exposure reference −1.5) | 0.8854, 0.8557 | kept on design grounds; gain unproven |
| 7 | 1 | B + C (narrow haze band) | 0.8613 | reverted, neutral |
| 8 | 2 | B + D (fine detail off) | 0.8815 | reverted |
| 9 | 3 | B + E (haze weight 3.0) | 0.8567 | reverted, no effect |
| 10 | 1 | B | 0.8602 | reference run |
| 11, 12, 13 | 2, 3, 1 | B + F (structure × 1.5) | 0.8961, 0.8790, 0.8730 | F kept |
| 14 | 2 | B + G (structure × 2.0) | 0.8914 | reverted, no gain |

**The one change in this pass (change H): coarse border channels × 2.0**

- **What:** the fc weights of conv2 channels 12–15 are doubled, in the same cells as before. These channels respond to a brightness step of more than 0.08 over about 8 pixels: the heart and chest-wall borders (12, 13) and the diaphragm (14, 15).
- **Why:** the hard normals have weak rib contrast, a grey lung and plenty of haze, so F cannot help them (pass 12: P01508, P01467 and P01941 all rose). A soft normal film should still have a definite heart border and diaphragm at coarse scale, even when its ribs are faint. Loss of those borders, the silhouette sign, is a classic sign of pneumonia. This is the one feature group I have not yet tested.
- **Risk:** the vertical-step channels also respond to ribs, so part of this change repeats F. The crisp pneumonias have sharp borders and will be pushed further down.
- **Bias:** I estimate the group's evidence at about −0.9 raw (weights summing to 8.8, mean activation roughly 0.1). My earlier estimates of this kind ran about half the true size, so I add 1.2. The raw bias goes from 13.3 to 14.5. This does not affect AUROC.

**How I will judge it**

- **Reference:** pass 12 (B + F, AUROC 0.8790), which shares 242 of the 256 images. This is a single change against a near-paired reference.
- **The swap, stated in advance (scores under B + F):**
  - Normals out: 0.60, 0.34, 0.20, 0.11, 0.07. Normals in: P00648 (about 0.70 at the current bias) and P01117 (about 0.34).
  - Low-scoring pneumonias out: 0.05, 0.28, 0.28. In: about 0.22, 0.36, 0.48.
  - Three easy normals leave, which counts against this pass; the lowest pneumonia leaves, which counts for it. My rough estimate is a net effect within ±0.003, but my pass 14 estimate of this kind was off.
- **AUROC rule:** I keep H only if AUROC is about 0.889 or higher.
- **Paired test:** the hard normals this change is aimed at (P01508, P01467, P01941, P01198, P01005) must fall relative to mid-range pneumonias. If they do not move, H has missed its target and I revert it, whatever the headline says.

```python
# weights_examples_practice_v15.py
# Baseline + change B (exposure reference -1.5) + change F (structure channels x 1.5).
# Change G (pass 14, structure x 2.0) reverted. Changes A, C, D, E reverted.
# Change H (new): fc weights of the coarse border channels (conv2 ch 12-15) x 2.0;
# raw bias 13.3 -> 14.5 to compensate.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 1.5                                  # change F: structure channels x 1.5 (G reverted)
    BORDER = 2.0                                  # change H: coarse border channels x 2.0

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5 * BORDER, -0.25 * BORDER, -0.5 * BORDER]
        fw[13, r] = [-0.5 * BORDER, -0.25 * BORDER, -0.5 * BORDER, 0.0]

    fw[14, 2] = -0.5 * BORDER                     # sharp diaphragm -> normal
    fw[14, 3] = -0.25 * BORDER
    fw[15, 1] = -0.2 * BORDER

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 14.5])                    # bias compensated for change H

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```

## USER

OK: api_runs/fable52/D_r1/pass_15.py -> 5,569 parameters, all shapes correct, all finite.
  conv1.weight   (16, 1, 5, 5)    min -0.6400  max +0.2222  mean -0.0325
  conv1.bias     (16,)            min -0.7200  max +0.8000  mean -0.0344
  conv2.weight   (32, 16, 3, 3)   min -20.0000  max +20.0000  mean +0.0008
  conv2.bias     (32,)            min -3.4000  max +0.0000  mean -0.2025
  fc.weight      (1, 512)         min -0.4500  max +0.6000  mean -0.0227
  fc.bias        (1,)             min +4.3500  max +4.3500  mean +4.3500
PRACTICE PASS 15/20  (n=256 practice images; label 1 = PNEUMONIA)
AUROC 0.8778 | accuracy 0.8086 | sensitivity 0.8396 | specificity 0.7246
mean P(pneumonia): pneumonia images 0.7486, normal images 0.3213
practice_image_id,label,p_pneumonia
P04207,1,0.8425
P02644,1,0.8838
P01117,0,0.3684
P02512,1,0.8523
P04448,1,0.6303
P02965,1,0.2428
P04233,1,0.7344
P00648,0,0.7393
P05819,1,0.5497
P03453,1,0.9396
P03726,1,0.8027
P04608,1,0.4216
P04280,1,0.7929
P05210,1,0.6221
P00654,0,0.5016
P01522,0,0.0599
P04445,1,0.9676
P03663,1,0.9676
P01490,0,0.6210
P05207,1,0.2136
P03114,1,0.7982
P05251,1,0.9179
P00747,0,0.4091
P05356,1,0.9324
P03729,1,0.3016
P02494,1,0.9874
P02532,1,0.9253
P03781,1,0.9180
P02407,1,0.9852
P03370,1,0.7027
P05635,1,0.7789
P02509,1,0.1615
P03350,1,0.9625
P02076,1,0.7767
P05810,0,0.7388
P02778,1,0.7936
P03458,1,0.9513
P03068,1,0.8078
P01396,0,0.0235
P01145,0,0.2820
P05774,1,0.7997
P00695,0,0.3695
P04080,1,0.2207
P03662,1,0.8833
P05718,1,0.8425
P05642,1,0.7942
P01675,0,0.0569
P05740,1,0.2824
P02182,1,0.8197
P03115,1,0.7238
P04160,1,0.8937
P04387,1,0.7501
P03495,1,0.8905
P04430,1,0.8047
P04489,1,0.9013
P01928,0,0.0539
P01903,0,0.0081
P01685,0,0.0561
P01303,0,0.0919
P00718,0,0.5393
P04427,1,0.3052
P02816,1,0.7348
P03855,1,0.6162
P04071,1,0.8642
P05166,1,0.8497
P03272,1,0.8578
P04488,1,0.9558
P01236,0,0.3357
P03393,1,0.9619
P01170,0,0.0597
P05056,1,0.8655
P05224,1,0.9445
P03318,1,0.9591
P04446,1,0.7887
P04444,1,0.8251
P05380,1,0.9587
P02781,1,0.9621
P03016,1,0.8072
P01059,0,0.0520
P04123,1,0.0852
P04091,1,0.8595
P02914,1,0.9509
P02079,1,0.5919
P05525,1,0.6100
P01550,0,0.2914
P02550,1,0.7533
P00768,0,0.0557
P01373,0,0.3291
P04090,1,0.9573
P04910,1,0.7258
P05725,1,0.8740
P01769,0,0.0231
P01692,0,0.1115
P02955,1,0.8931
P03086,1,0.9225
P04502,1,0.9642
P05167,1,0.1825
P05107,1,0.8830
P05804,1,0.7949
P01867,0,0.5870
P01498,0,0.1056
P03631,1,0.9316
P05032,1,0.6525
P02358,1,0.8729
P05225,1,0.9205
P02551,1,0.8034
P05580,1,0.9530
P05058,1,0.9357
P02164,1,0.0986
P00789,0,0.0498
P01198,0,0.8278
P00854,0,0.7335
P02915,1,0.9301
P01021,0,0.1150
P05641,1,0.9169
P01962,1,0.8629
P03373,1,0.9272
P04491,1,0.8140
P03222,1,0.8045
P02558,1,0.5209
P01111,0,0.7331
P03199,1,0.8058
P04340,1,0.5328
P04482,1,0.7601
P04310,1,0.8515
P05120,1,0.9297
P05027,1,0.9073
P05653,1,0.3241
P02068,1,0.6863
P04292,1,0.9484
P04988,1,0.9071
P03351,1,0.9317
P01508,0,0.8844
P02037,1,0.9150
P05252,1,0.9713
P05031,1,0.2447
P05159,1,0.6170
P05421,1,0.9402
P02178,1,0.7303
P01046,0,0.2795
P00749,0,0.1624
P03117,1,0.5799
P02067,1,0.9592
P01461,0,0.5002
P02972,1,0.9848
P01334,0,0.3014
P01689,0,0.4325
P01998,1,0.8239
P03454,1,0.5908
P04426,1,0.0935
P02476,1,0.8958
P05060,1,0.4123
P04500,1,0.9558
P04869,1,0.7957
P04208,1,0.3496
P02548,1,0.3170
P03780,1,0.2985
P02796,1,0.7515
P01399,0,0.1357
P04089,1,0.8987
P02131,1,0.1137
P04504,1,0.9097
P03542,1,0.8215
P01382,0,0.7355
P03727,1,0.7982
P00751,0,0.4329
P01326,0,0.1078
P01566,0,0.1694
P01603,0,0.0346
P04232,1,0.9555
P04837,1,0.9234
P03670,1,0.9758
P04603,1,0.8926
P01512,0,0.1511
P02365,1,0.1458
P02782,1,0.7520
P05270,1,0.8307
P02271,1,0.9653
P03635,1,0.7718
P03305,1,0.9435
P04623,1,0.6335
P00734,0,0.2123
P02798,1,0.8889
P02557,1,0.1726
P02398,1,0.3712
P02101,1,0.8821
P01238,0,0.0384
P04124,1,0.8734
P04946,1,0.4249
P02508,1,0.9894
P02540,1,0.9569
P04498,1,0.8092
P05537,1,0.9621
P03534,1,0.7611
P01817,0,0.1663
P03048,1,0.6618
P05823,1,0.6005
P05739,1,0.9797
P02477,1,0.2764
P05555,1,0.6080
P01804,0,0.1810
P00776,0,0.6296
P01141,0,0.1864
P02631,1,0.4951
P00684,0,0.0057
P00853,0,0.7098
P01176,0,0.0664
P00798,0,0.6439
P01005,0,0.7615
P00840,0,0.2810
P03315,1,0.9868
P04436,1,0.8964
P02027,1,0.7355
P01564,0,0.7004
P04503,1,0.9861
P01402,0,0.3192
P04450,1,0.9307
P01254,0,0.4732
P03087,1,0.9471
P01467,0,0.8779
P00748,0,0.1177
P05165,1,0.1125
P04429,1,0.8660
P03047,1,0.7654
P04119,1,0.4743
P03120,1,0.6592
P01971,1,0.9376
P03035,1,0.3869
P04428,1,0.8209
P04639,1,0.5957
P03129,1,0.8121
P02553,1,0.8096
P02360,1,0.7551
P04622,1,0.3249
P01941,0,0.8767
P01243,0,0.0739
P05673,1,0.9163
P05584,1,0.8006
P01698,0,0.1925
P04487,1,0.8293
P02620,1,0.6159
P04434,1,0.9326
P03069,1,0.4881
P02124,1,0.9753
P05055,1,0.7876
P01542,0,0.0594
P01800,0,0.2588
P01471,0,0.3541
P05615,1,0.9422
P00857,0,0.2061
P02783,1,0.8083
P01973,1,0.7781
P01171,0,0.1204
P04937,1,0.9549
P04439,1,0.5393
P04777,1,0.9470

## FABLE52 (turn 15)

**FINAL**

The file below is identical to the weights run in passes 12 and 13: the pass 1 design plus change B (balanced exposure reference) and change F (structure channels × 1.5), with raw bias 13.3. I am stopping at 15 of the 20 passes.

## Result of pass 15 (change H, coarse border channels × 2.0): reverted

| Batch 3 | Weights | AUROC | Sens. | Spec. | Mean P (pneumonia / normal) |
|---|---|---|---|---|---|
| Pass 12 | B + F | 0.8790 | 0.815 | 0.778 | 0.716 / 0.287 |
| Pass 15 | B + F + H | 0.8778 | 0.840 | 0.725 | 0.749 / 0.321 |

- **Headline:** −0.001 on 242 shared images. My rule was to keep H only at about 0.889 or higher, so H fails. I had estimated the image swap at within ±0.003, so H's effect on ranking is about zero.
- **Paired test, in logits (uniform bias shift +0.36):** the target normals did not fall; they rose slightly more than the pneumonias.
  - The five target normals (P01508, P01467, P01941, P01198, P01005) rose by 0.25–0.28.
  - Thirteen mid-range pneumonias rose by 0.15–0.26, mean about 0.22.
  - Twelve mid-range normals rose by 0.12–0.25, mean about 0.20.
  - The easiest normals rose by only 0.00–0.06.
- **What this means:** I expected soft normal films to keep a definite heart border and diaphragm at coarse scale. They have the weakest coarse borders of any group. The border channels mostly re-identify the films that were already confidently normal.

## Why I am stopping here

- H was the last feature group I had not tested. Changes G and H show that re-weighting existing channels no longer changes the ranking.
- I have no further change with a mechanism I believe in. More passes would mean adjusting weights against differences of about 0.005, which pass 10 showed is smaller than the effect of swapping 14 images.
- The final weights have already been measured on all three practice batches (passes 11, 12, 13), so no confirmation run is needed.

## Every pass I used

| Pass | Batch | What changed and why | AUROC | Decision |
|---|---|---|---|---|
| 1 | 1 | Initial design, set by eye from the 16 examples | 0.8727 | baseline |
| 2 | 2 | Nothing; baseline on the second batch | 0.8792 | baseline |
| 3 | 3 | Nothing; baseline on the third batch | 0.8432 | baseline |
| 4 | 1 | A: plain "dark" channel off in outer columns (suspected dark background beside arms was read as lung) | 0.8718 | reverted, no effect |
| 5 | 2 | B: exposure reference on rows 0 and 3 from −0.8 to −1.5, so the brightness term sums to zero | 0.8854 | kept provisionally |
| 6 | 3 | Nothing; B on the third batch | 0.8557 | B kept |
| 7 | 1 | C: haze band narrowed to exclude heart-level brightness | 0.8613 | reverted, neutral |
| 8 | 2 | D: fine-detail channel weight set to 0 (unsure of its sign) | 0.8815 | reverted; sign confirmed, small effect |
| 9 | 3 | E: haze weight 2.0 → 3.0 | 0.8567 | reverted, no effect |
| 10 | 1 | Nothing; B alone as a paired reference on batch 1 | 0.8602 | reference |
| 11 | 2 | F: rib-contrast and edge channels × 1.5 (edge contrast depends less on exposure) | 0.8961 | kept provisionally |
| 12 | 3 | Bias only, 11.3 → 13.3; F on the third batch | 0.8790 | F confirmed |
| 13 | 1 | Nothing; F on batch 1 against pass 10 | 0.8730 | F confirmed (+0.013 paired) |
| 14 | 2 | G: structure × 2.0 instead of × 1.5 | 0.8914 | reverted, no gain |
| 15 | 3 | H: coarse border channels × 2.0 (silhouette sign) | 0.8778 | reverted, missed its target |

Things to know about this record:

- **Comparisons were never fully paired.** The window slides by 14 images each cycle, and I never computed AUROC on shared images only. All paired evidence is hand comparison of individual scores.
- **F is the only change with a demonstrated gain.** It improved all three batches, by about +0.01 to +0.02 AUROC after allowing for image swaps.
- **B is kept on design grounds; its gain is unproven.** Part of its effect may also come from positioning and not exposure: many normal examples have the chin in the top row, and B counts a bright top row towards normal. That habit may not hold at another hospital.
- **One reading was wrong and later corrected.** In pass 8 I said C cost 0.011 AUROC; pass 10 showed it was neutral. Change E was motivated by that error, and E is reverted.
- **Two groups of hard cases are unsolved.** Soft, grey, weak-edged normals score 0.7–0.9, and crisp dark-lunged pneumonias score below 0.1. No change moved either group.

## What I saw in the examples

- **Normal films:** dark lungs (about 0.15–0.3) crossed by crisp bright ribs, with sharp heart and diaphragm borders.
- **Typical pneumonia films:** veiled mid-grey lungs (about 0.35–0.5), faint ribs, blurred borders, whiter lower zones.
- **Hard pneumonias (07, 09):** nearly as crisp and dark as normals.
- **Geometry:** lungs sit in grid rows 1–2; the mediastinum straddles columns 1–2. Black bars sit in rows 0 and 3 in both classes, so bar size gets no weight.

## conv1 filters (5×5)

| Filter | Computes | Purpose |
|---|---|---|
| 0 | 5×5 mean brightness m | local brightness |
| 2 | relu(0.8 − 16m) | true black: bars and masked background |
| 3, 4 | relu(0.42 − m), relu(0.27 − m) | their difference is a saturating "dark like aerated lung" ramp |
| 5–8 | relu(m − t), t = 0.30, 0.42, 0.60, 0.72 | build the mid-grey band and the bright ramp |
| 9, 10 | vertical gradient, both polarities | rib edges, diaphragm |
| 11, 12 | horizontal gradient, both polarities | heart and chest-wall borders |
| 13, 14 | centre-surround, on and off | fine detail |
| 1, 15 | zero | unused |

## conv2 channels

Edge and darkness channels subtract the black detector over 3×3, so bars and their edges are suppressed.

| Channel | Combines | Evidence for |
|---|---|---|
| 0 | dark, not black | normal |
| 1 | mid-grey band (plateau 0.42–0.60) and low edge energy: haze | pneumonia |
| 2 | mean of all four gradients, thresholded: rib contrast | normal |
| 3 | brightness with black filled in as 0.6 | pneumonia in the lung zone; reference in rows 0 and 3 |
| 4 | bright fraction (0.60–0.72 ramp) | pneumonia in lateral and lower zones |
| 5 | black fraction | not used (weight 0) |
| 6–9 | each edge polarity, thresholded | normal |
| 10 | fine-detail energy | normal |
| 11 | dark and ribs nearby: aerated lung | normal |
| 12–15 | coarse brightness steps right, left, down, up | normal |
| 16–31 | zero | unused |

## Final layer and bias

- **Lung-zone map:** rows 1–2, with columns 1–2 at weight 1 and columns 0 and 3 at 0.5.
- **Towards normal:** dark lung −1.0, aerated lung −1.0, rib contrast −0.9, each edge polarity −0.6, fine detail −0.3, and the coarse borders in the cells where bars and padding cannot fake them.
- **Towards pneumonia:** haze +2.0 (central columns), lung-zone brightness +1 to +2, bright fraction +0.25 to +0.5 in lateral and lower cells.
- **Exposure reference:** −1.5 per cell on rows 0 and 3 of the brightness channel. This balances the +12 of lung-zone brightness, so a uniform brightness offset cancels.
- **Bias:** raw 13.3, times the global scale 0.3. I first estimated it from typical evidence sums, then re-centred it after F from the measured logit shift.
- **Operating point:** this bias gave sensitivity/specificity of 0.82/0.78 on batch 3 and 0.78/0.77 on batch 1. By hand count from pass 11 it gives about 0.76/0.90 on batch 2.

## Expected AUROC

- **Same hospital, held out:** about 0.87. The practice batches gave 0.873–0.896, and I shade this down because F was selected on those images.
- **Other hospital:** about 0.75, with wide uncertainty. The dark and haze thresholds are absolute grey levels, and nothing here was tested on other-hospital films.

```python
# weights_examples_practice_final.py
# Final weights = pass 1 design + change B (balanced exposure reference, -1.5 on rows 0 and 3 of
# conv2 ch 3) + change F (fc weights of structure channels, conv2 ch 2 and 6-9, x 1.5).
# Raw bias 13.3. Identical to the weights run in practice passes 12 and 13.
# Changes A, C, D, E, G, H were tested and reverted.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: unused (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: unused (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic only, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # 16-31: unused (zeros)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 1.5                                  # change F: structure channels x 1.5

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5, -0.25, -0.5]
        fw[13, r] = [-0.5, -0.25, -0.5, 0.0]

    fw[14, 2] = -0.5                              # sharp diaphragm -> normal
    fw[14, 3] = -0.25
    fw[15, 1] = -0.2

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 13.3])                    # bias re-centred after change F

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```