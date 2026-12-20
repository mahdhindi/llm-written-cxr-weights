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

Nothing here has been run: the thresholds come from eyeballing the 16 images and the bias from mental arithmetic, so the ranking (AUROC) should be more trustworthy than the 0.5 cut-off.

## What I saw in the examples

- **Normal films** have dark, crisp lungs (roughly 0.15–0.35 between the ribs), high rib-to-lung contrast, a bright mediastinum (above about 0.6), and sharp heart borders and diaphragm domes.
- **Most pneumonia films** (01, 03, 10, 15, 16, part of 06) are hazy. The lungs sit in mid-grey (roughly 0.35–0.55), ribs are low-contrast, and heart borders and diaphragm are blurred (silhouette sign).
- **Two pneumonia films will probably be missed.** 07 and 09 have dark, crisp lungs and look near-normal at this resolution.
- **Lung position.** The lungs sit almost entirely in grid rows 1–2. Their medial two-thirds are in columns 1–2. Columns 0 and 3 hold the lateral lung strip plus chest wall, arms and background.
- **A shortcut I chose not to use.** Pneumonia films here tend to be wide (black bars top and bottom) and normal films narrow (bars at the sides). That is an acquisition artefact and will not transfer to another hospital. A "black-kill" signal removes every feature next to pure black, and row 0 is ignored. Row 3 is used only by the diaphragm-edge channel, so a small leak may remain there.

## conv1 (16 filters)

| ch | detects |
|---|---|
| 0 | Pure black (padding): 1 at intensity 0, 0 above 0.04. Used only as a veto. |
| 1–6 | "Darker than T" ramps, relu(T − local mean), for T = 0.22, 0.30, 0.38, 0.46, 0.54, 0.62. |
| 7–14 | Eight oriented edge detectors (derivative of Gaussian, every 45°, signed, zero-sum, small noise threshold). |
| 15 | Fine-detail centre-surround (thin bright lines such as vessels and rib cortices). |

The local mean in channels 0–6 uses an off-centre kernel that barely touches the conv zero padding, so the frame edge does not look like dark lung. After max-pooling, each ramp reports the darkest spot in the block, which means the intercostal gaps are measured rather than the ribs.

## conv2 (12 channels used, 20 left at zero)

| ch | combines | evidence for |
|---|---|---|
| 0 DARK1 | Soft step: 0 above 0.46, 1 below 0.30 (aerated lung). | normal |
| 1 DARK2 | Soft step: 0 above 0.30, 1 below 0.22 (very dark lung). | normal |
| 2 HAZE | Trapezoid band: 1 for 0.38–0.54, 0 below 0.30 and above 0.62, suppressed when neighbours are dark. This is homogeneous mid-grey. | pneumonia |
| 3 SOLID | 3×3 neighbourhood mostly dark (interior of a large aerated region, not thin slivers). | normal |
| 4, 5 EDGE | Sum of all edge and fine-detail channels with thresholds 0.10 and 0.40. The final layer takes A − B, giving edge energy clipped at 0.30, so wires and electrodes cannot dominate. | normal |
| 6, 7 DIA | Horizontally extended "dark above, bright below" edge (diaphragm dome, costophrenic region), clipped the same way. | normal |
| 8, 9 HB-R | Vertically extended "dark left, bright right" edge (right heart border, left lateral lung edge), clipped. | normal |
| 10, 11 HB-L | The mirror image (left heart border, right lateral lung edge), clipped. | normal |

Every channel subtracts a large multiple of the black-kill signal over its 3×3 neighbourhood.

## Final layer

All weights below are multiplied by a global scale of 0.5.

- **Darkness and haze:** rows 1–2 only. In central columns 1–2 the weights are DARK1 −1.5, DARK2 −0.6, SOLID −0.6 and HAZE +1.5. Lateral columns 0 and 3 get about 40% of that, because background air and arms pollute them.
- **Self-calibration:** DARK1 and HAZE have equal and opposite central weights. That part of the logit asks "is the central thorax more mid-grey than dark?", which needs little bias.
- **Edge energy:** −3 on central cells and −1.2 on lateral cells, rows 1–2.
- **Diaphragm:** −3 on rows 2–3, all columns, because the dome straddles that boundary.
- **Heart and lung borders:** −3, each polarity only where anatomy puts it. HB-R is read in columns 1 and 3, HB-L in columns 0 and 2, rows 1–2.
- **Row 0** (neck, shoulders, clavicles) is ignored.

## Bias

I estimated each feature's cell sums for a typical normal and a typical hazy pneumonia. That gave a logit of about −11 for normal and −0.7 for pneumonia before the bias, with a midpoint of about −5.9. I set the bias to +6.0 (3.0 after the 0.5 scale), a slight lean toward calling pneumonia.

## Expected performance

- **Held-out films from the same source:** AUROC about 0.80, plausible range 0.70–0.88.
- **Different hospital:** AUROC about 0.65–0.72, since the features are absolute-intensity and contrast based.
- **Accuracy at 0.5:** much less certain, perhaps 65–75%, with sensitivity and specificity possibly lopsided.

A gradient-trained version of the same network should beat this.

```python
# weights_examples.py
import numpy as np
import math

def make_weights():
    # ------------------------------------------------------------------
    # conv1 : 16 filters, 5x5, stride 2
    # ------------------------------------------------------------------
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    # local-mean kernel, shifted so it (almost) never touches the conv zero padding
    a = np.array([0.0, 0.1, 0.4, 0.4, 0.1])
    box = np.outer(a, a)                      # sums to 1

    # ch0: pure-black detector (padding bars): 1 at m=0, 0 for m>=0.04
    w1[0, 0] = -25.0 * box
    b1[0] = 1.0

    # ch1..6: "darker than T" ramps  relu(T - m)
    thr = [0.22, 0.30, 0.38, 0.46, 0.54, 0.62]
    for i, t in enumerate(thr):
        w1[1 + i, 0] = -box
        b1[1 + i] = t

    # ch7..14: oriented derivative-of-Gaussian edges, direction k*45deg
    # k=0: brighter to the right, k=2: brighter below, k=4: brighter to the left, k=6: brighter above
    sigma = 1.2
    for k in range(8):
        ang = k * math.pi / 4.0
        dx, dy = math.cos(ang), math.sin(ang)
        K = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                y, x = i - 2, j - 2
                K[i, j] = (dx * x + dy * y) * math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        K[np.abs(K) < 1e-12] = 0.0
        K = K / K[K > 0].sum()                # unit step edge -> response ~1
        K = K - K.mean()                      # exactly zero-sum
        w1[7 + k, 0] = K
        b1[7 + k] = -0.03

    # ch15: fine-detail centre-surround (thin bright lines)
    g3 = np.zeros((5, 5), dtype=np.float64)
    g3[1:4, 1:4] = np.outer([1.0, 2.0, 1.0], [1.0, 2.0, 1.0]) / 16.0
    g5 = np.outer([1.0, 4.0, 6.0, 4.0, 1.0], [1.0, 4.0, 6.0, 4.0, 1.0]) / 256.0
    w1[15, 0] = 4.0 * (g3 - g5)
    b1[15] = -0.03

    # ------------------------------------------------------------------
    # conv2 : 32 channels (12 used), 3x3
    # ------------------------------------------------------------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    KILL = 0
    T22, T30, T38, T46, T54, T62 = 1, 2, 3, 4, 5, 6
    E = 7            # edge channel for direction k is E + k
    FINE = 15
    KILL_STRENGTH = 6.0

    def add_kill(ch):
        w2[ch, KILL, :, :] -= KILL_STRENGTH

    # 0 DARK1: soft step, 0 above 0.46 -> 1 below 0.30
    w2[0, T46, 1, 1] = 1.0 / 0.16
    w2[0, T30, 1, 1] = -1.0 / 0.16
    add_kill(0)

    # 1 DARK2: soft step, 0 above 0.30 -> 1 below 0.22
    w2[1, T30, 1, 1] = 1.0 / 0.08
    w2[1, T22, 1, 1] = -1.0 / 0.08
    add_kill(1)

    # 2 HAZE: trapezoid band 0.30 / 0.38 ... 0.54 / 0.62, suppressed by dark neighbours
    w2[2, T62, 1, 1] += 12.5
    w2[2, T54, 1, 1] -= 12.5
    w2[2, T38, 1, 1] -= 12.5
    w2[2, T30, 1, 1] += 12.5
    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1:
                continue
            w2[2, T30, i, j] -= 0.4 * 12.5
            w2[2, T22, i, j] += 0.4 * 12.5
    add_kill(2)

    # 3 SOLID: interior of large dark area: relu(2*mean3x3(DARK1) - 1)
    w2[3, T46, :, :] = 2.0 / (9.0 * 0.16)
    w2[3, T30, :, :] = -2.0 / (9.0 * 0.16)
    b2[3] = -1.0
    add_kill(3)

    # 4,5 EDGE_A / EDGE_B: all-orientation edge energy, two thresholds (clip built in fc)
    for ch, th in ((4, 0.10), (5, 0.40)):
        for c in range(E, 16):
            w2[ch, c, 1, 1] = 1.0
        b2[ch] = -th
        add_kill(ch)

    # 6,7 DIA_A / DIA_B: horizontally extended "dark above, bright below" edge
    for ch, th in ((6, 0.22), (7, 0.52)):
        w2[ch, E + 2, 1, 0] = 1.0 / 3.0
        w2[ch, E + 2, 1, 1] = 1.0 / 3.0
        w2[ch, E + 2, 1, 2] = 1.0 / 3.0
        w2[ch, E + 1, 1, 1] = 0.5
        w2[ch, E + 3, 1, 1] = 0.5
        b2[ch] = -th
        add_kill(ch)

    # 8,9 HBR_A / HBR_B: vertically extended "dark left, bright right" edge
    for ch, th in ((8, 0.22), (9, 0.52)):
        w2[ch, E + 0, 0, 1] = 1.0 / 3.0
        w2[ch, E + 0, 1, 1] = 1.0 / 3.0
        w2[ch, E + 0, 2, 1] = 1.0 / 3.0
        w2[ch, E + 1, 1, 1] = 0.5
        w2[ch, E + 7, 1, 1] = 0.5
        b2[ch] = -th
        add_kill(ch)

    # 10,11 HBL_A / HBL_B: vertically extended "bright left, dark right" edge
    for ch, th in ((10, 0.22), (11, 0.52)):
        w2[ch, E + 4, 0, 1] = 1.0 / 3.0
        w2[ch, E + 4, 1, 1] = 1.0 / 3.0
        w2[ch, E + 4, 2, 1] = 1.0 / 3.0
        w2[ch, E + 3, 1, 1] = 0.5
        w2[ch, E + 5, 1, 1] = 0.5
        b2[ch] = -th
        add_kill(ch)

    # channels 12..31 intentionally zero

    # ------------------------------------------------------------------
    # fc : [1, 512], index = channel*16 + row*4 + col
    # ------------------------------------------------------------------
    F = np.zeros((32, 4, 4), dtype=np.float64)
    central = [(1, 1), (1, 2), (2, 1), (2, 2)]
    lateral = [(1, 0), (1, 3), (2, 0), (2, 3)]

    def put(ch, cells, val):
        for (r, c) in cells:
            F[ch, r, c] += val

    # darkness (normal evidence) and haze (pneumonia evidence)
    put(0, central, -1.5); put(0, lateral, -0.6)      # DARK1
    put(1, central, -0.6); put(1, lateral, -0.3)      # DARK2
    put(2, central, +1.5); put(2, lateral, +0.4)      # HAZE
    put(3, central, -0.6); put(3, lateral, -0.3)      # SOLID

    # clipped edge energy: -(A - B)
    put(4, central, -3.0); put(4, lateral, -1.2)
    put(5, central, +3.0); put(5, lateral, +1.2)

    # diaphragm / costophrenic edge, rows 2-3, all columns
    dia_cells = [(r, c) for r in (2, 3) for c in range(4)]
    put(6, dia_cells, -3.0)
    put(7, dia_cells, +3.0)

    # heart / lung borders, polarity matched to anatomy
    hbr_cells = [(1, 1), (2, 1), (1, 3), (2, 3)]
    hbl_cells = [(1, 0), (2, 0), (1, 2), (2, 2)]
    put(8, hbr_cells, -3.0); put(9, hbr_cells, +3.0)
    put(10, hbl_cells, -3.0); put(11, hbl_cells, +3.0)

    SCALE = 0.5
    fc_w = (SCALE * F).reshape(1, 512)
    fc_b = np.array([SCALE * 6.0], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
```