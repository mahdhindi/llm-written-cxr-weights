## USER (prompt, 17 images attached)

You will write, by hand, every weight of a small convolutional neural network that detects pneumonia in frontal chest X-rays. No training of any kind will happen: no loss function, no gradients, no optimisation, no tools, and no feedback before your weights are scored. Your weights will be loaded exactly as you write them and scored once on X-rays you will never see, including X-rays from a different hospital.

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
# weights_examples.py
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

# Hand-written weights for a pneumonia-detecting CNN

Nothing here has been run: every magnitude and the bias come from estimating pixel values in the 16 examples by eye.

## What I saw in the examples

- **Normal lungs are dark and crisp.** The air between the ribs sits at roughly 0.15–0.35, and the ribs stand out sharply against it (examples 04, 05, 11, 12, 14).
- **Pneumonia lungs are grey and washed out.** The air between the ribs sits at roughly 0.4–0.55, the rib-to-lung contrast is about half, and some regions are smooth grey with no visible ribs (01, 03, 06, 10, 16).
- **Where the lungs sit.** They occupy mostly grid rows 1–2. The inner half of each lung and the mediastinum fall in columns 1–2; the outer lung, chest wall, arms and background fall in columns 0 and 3.
- **Nuisances.** These are the black padding bars, the image frame, the "R" marker, wires, and dark air beside the chest in wide shots.
- **Shortcuts I did not use.** In these examples the normals tend to show a bright chin at top centre, and the "R" marker and bar sizes differ by class. These would not hold at another hospital, so I gave them no weight.
- **Cases I expect to get wrong.** Pneumonia with dark, crisp lungs (09), and dim, low-contrast normals (02, 08, 13).

## conv1 (16 filters)

- **Channel 0** is a constant 1. It lets conv2 recognise the image frame, because zero padding makes its 3 × 3 sum fall below 9 there.
- **Channel 1** is a "pure black" indicator, ReLU(1 − blur/0.03). It marks padding bars.
- **Channels 2–7** are darkness ramps, ReLU((t − blur)/0.12) for t = 0.15, 0.27, 0.39, 0.51, 0.63, 0.75. Because they decrease with brightness, the max-pool turns them into functions of the local minimum, which is the air between ribs rather than the ribs.
- **Channels 8–15** are smoothed gradient detectors in 8 directions (4 orientations × 2 polarities), scaled so a rib edge of height 0.25 gives about 1.

## conv2 (12 channels used, 20 left at zero)

Every used channel is switched off on the frame border and next to pure black.

- **Channels 0–5** are a soft histogram of the between-rib brightness. Differences of adjacent ramps give tent-shaped bins peaking at 0.15, 0.27, 0.39, 0.51 and 0.63, plus a "bright" bin above 0.75.
- **Channels 6–8** are total edge energy at three thresholds. The final layer subtracts them in pairs to get two bounded measures: "some rib edge here" and "strong rib edge here". Bounding stops wires and text from dominating.
- **Channels 9–10** are "crisp aerated lung": edge energy AND dark surroundings, again as a bounded pair. Dark background without ribs and bright areas with edges both score zero.
- **Channel 11** is "smooth haze": mid-grey surroundings minus edge energy. It fires on hazy or consolidated lung.

## Final layer

- **Cells.** Rows 1–2 carry almost all the weight: columns 1–2 at 1.0, and columns 0 and 3 at 0.7 for normal-lung evidence but 0.5 for haze evidence, since soft tissue confounds haze there. Rows 0 and 3 are near zero because they hold bars, neck, shoulders and abdomen.
- **Evidence for normal (negative weights).** The two dark bins, both edge measures, and most strongly the crisp-aerated-lung channel.
- **Evidence for pneumonia (positive weights).** The mid-grey and brighter bins in the lung cells, and the smooth-haze channel.

## Bias

I estimated a typical crisp normal at about −3.9 before bias and a typical hazy pneumonia at about +0.9. The midpoint would give a bias of about +1.5; I set +1.4. The positive value means "pneumonia unless clearly aerated, crisp lung is found". If my magnitude estimates are off, accuracy at P = 0.5 will suffer but AUROC will not.

## Predicted AUROC

I expect about 0.80 on held-out images from the same source (plausible range 0.70–0.88). On the other hospital I expect about 0.65, because the features depend on absolute brightness and contrast. Both should be clearly below a trained network.

```python
# weights_examples.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    # ---------------- conv1 ----------------
    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0          # binomial smoothing
    B = np.outer(b, b)                                       # 5x5 blur, sum 1
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0          # derivative, step of height h -> h
    GY = np.outer(d, b)                                      # + when brighter below
    GX = np.outer(b, d)                                      # + when brighter to the right

    T0 = 0.03                                                # "pure black" knot
    T = [0.15, 0.27, 0.39, 0.51, 0.63, 0.75]                 # darkness knots
    STEP = 0.12
    EG, ETH = 4.0, 0.06                                      # edge gain / noise threshold

    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    # ch0: constant 1
    c1b[0] = 1.0
    # ch1: black indicator  relu(1 - blur/0.03)
    c1w[1, 0] = -B / T0
    c1b[1] = 1.0
    # ch2..7: darkness ramps relu((t - blur)/0.12)
    for k, t in enumerate(T):
        c1w[2 + k, 0] = -B / STEP
        c1b[2 + k] = t / STEP
    # ch8..15: 8 directional gradients
    r2 = 1.0 / math.sqrt(2.0)
    dirs = [GY, -GY, GX, -GX,
            (GY + GX) * r2, -(GY + GX) * r2,
            (GY - GX) * r2, -(GY - GX) * r2]
    for k, K in enumerate(dirs):
        c1w[8 + k, 0] = EG * K
        c1b[8 + k] = -ETH

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    CONST, BLK = 0, 1
    D15, D27, D39, D51, D63, D75 = 2, 3, 4, 5, 6, 7
    EDGES = list(range(8, 16))
    KC, KB = 3.0, 3.0                                        # frame / black gating strength

    def gate(ch):
        # 0 in the interior; strongly negative on the frame border or next to pure black
        c2w[ch, CONST, :, :] += KC
        c2b[ch] -= 9.0 * KC
        c2w[ch, BLK, :, :] -= KB

    def centre(ch, inp, w):
        c2w[ch, inp, 1, 1] += w

    def spread(ch, inp, w):
        # half on the centre, half as a 3x3 average
        c2w[ch, inp, :, :] += 0.5 * w / 9.0
        c2w[ch, inp, 1, 1] += 0.5 * w

    def edges(ch, w):
        for e in EDGES:
            centre(ch, e, w)

    # soft histogram of local-minimum brightness (tents of half-width 0.12)
    # ch0: peak 0.15
    centre(0, D27, 1.0); centre(0, D15, -2.0); centre(0, BLK, 0.25); gate(0)
    # ch1: peak 0.27
    centre(1, D39, 1.0); centre(1, D27, -2.0); centre(1, D15, 1.0); gate(1)
    # ch2: peak 0.39
    centre(2, D51, 1.0); centre(2, D39, -2.0); centre(2, D27, 1.0); gate(2)
    # ch3: peak 0.51
    centre(3, D63, 1.0); centre(3, D51, -2.0); centre(3, D39, 1.0); gate(3)
    # ch4: peak 0.63
    centre(4, D75, 1.0); centre(4, D63, -2.0); centre(4, D51, 1.0); gate(4)
    # ch5: bright (ramp 0.63 -> 0.75, then 1)
    c2b[5] += 1.0; centre(5, D75, -1.0); centre(5, D63, 1.0); gate(5)

    # edge energy E = sum(8 directions)/2.5  (~4x step height per edge), three thresholds
    for ch, th in ((6, 0.4), (7, 1.0), (8, 1.8)):
        edges(ch, 0.4)
        c2b[ch] -= th
        gate(ch)

    # crisp aerated lung: q = E + 1.5*dark - 1.5,
    # dark = trapezoid over min-brightness (1 on 0.15..0.27, 0.5 at 0.39, 0 at 0.03 and 0.51)
    for ch, th in ((9, 0.1), (10, 0.7)):
        edges(ch, 0.4)
        spread(ch, D51, 1.5 * 0.5)
        spread(ch, D27, 1.5 * -0.5)
        spread(ch, D15, 1.5 * -1.0)
        spread(ch, BLK, 1.5 * 0.25)
        c2b[ch] -= 1.5 + th
        gate(ch)

    # smooth haze: mid-grey (trapezoid 0.27..0.63, flat 0.39..0.51) minus 0.7*E
    spread(11, D63, 1.0); spread(11, D51, -1.0); spread(11, D39, -1.0); spread(11, D27, 1.0)
    edges(11, -0.7 * 0.4)
    gate(11)

    # ---------------- fc ----------------
    L = np.array([[0.00, 0.20, 0.20, 0.00],
                  [0.70, 1.00, 1.00, 0.70],
                  [0.70, 1.00, 1.00, 0.70],
                  [0.15, 0.00, 0.00, 0.15]])                 # aerated-lung evidence map
    M = np.array([[0.00, 0.20, 0.20, 0.00],
                  [0.50, 1.00, 1.00, 0.50],
                  [0.50, 1.00, 1.00, 0.50],
                  [0.00, 0.00, 0.00, 0.00]])                 # haze evidence map

    fc = np.zeros((32, 4, 4), dtype=np.float64)
    fc[0] = -0.30 * L          # dark air (0.15)            -> normal
    fc[1] = -0.25 * L          # dark air (0.27)            -> normal
    fc[2] = 0.0 * L            # 0.39: ambiguous
    fc[3] = 0.20 * M           # grey lung (0.51)           -> pneumonia
    fc[4] = 0.15 * M           # denser (0.63)              -> pneumonia
    fc[5] = 0.05 * M           # bright tissue in lung zone -> weak pneumonia

    we1, we2 = -0.15, -0.25    # bounded "edge present" / "strong edge present" -> normal
    fc[6] = (we1 / 0.6) * L
    fc[7] = (-we1 / 0.6 + we2 / 0.8) * L
    fc[8] = (-we2 / 0.8) * L

    wq = -0.50                 # bounded "crisp aerated lung" -> normal
    fc[9] = (wq / 0.6) * L
    fc[10] = (-wq / 0.6) * L

    fc[11] = 0.40 * M          # smooth haze -> pneumonia

    fcw = fc.reshape(1, 512)   # index = channel*16 + row*4 + col
    fcb = np.array([1.4], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
```