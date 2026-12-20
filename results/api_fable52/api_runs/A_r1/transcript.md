## USER (prompt, 0 images attached)

You will write, by hand, every weight of a small convolutional neural network. No training of any kind will happen: no data, no loss function, no gradients, no optimisation, no tools, and no feedback before your weights are scored. Your weights will be loaded exactly as you write them and scored once on images you will never see. Use your reasoning and any medical, radiological and image-processing knowledge you have to decide what each part of the network should compute, and then write weights that compute it.

## The task

Each input is one frontal chest X-ray of a child aged one to five, from a paediatric hospital. Each image is either NORMAL (label 0) or PNEUMONIA (label 1; bacterial or viral pneumonia, as diagnosed by physicians). The network must output a score whose sigmoid is P(pneumonia). About three quarters of the images available for development are pneumonia.

## How every image is prepared before it reaches the network (this is the actual code path)

1. The original image (a JPEG of varying size and aspect ratio, a few hundred to about three thousand pixels per side) is converted to single-channel grayscale, 8-bit.
2. It is padded to a square with black (value 0) bars, centred, on the shorter side.
3. The square is resized to 224 × 224 pixels.
4. The network receives it as values in [0, 1]: 0 = black, 1 = white. As in all radiographs, air (including the normal lungs) is dark and dense tissue, bone, fluid and consolidation are bright.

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

On a held-out set of children who appear nowhere else, collected separately from the development images. Primary metric: AUROC. Also reported: accuracy at P = 0.5, sensitivity (pneumonia recall) and specificity (normal recall). Your network will be compared with the same architecture trained by gradient descent and with larger trained networks.

## What to send back

One Python file, and nothing else in a code block:

```python
# weights_zeroshot.py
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

Rules for the file: it may import only `numpy` and `math`; it must not read or write files, use the network, or use random numbers (every value must follow from a formula or constant you chose); it must return exactly the six arrays above. Writing weights with loops and formulas (for example a Gaussian or an oriented edge kernel) is encouraged.

Before the code, explain in plain language: what each conv1 filter detects, what each conv2 channel combines, which 4 × 4 grid cells and channels the final layer weighs and why, and how you set the bias. Then give your own prediction of the AUROC you expect.

## FABLE52 (turn 0)

## Design in plain language

Nothing here was run or tested. Every number comes from reasoning about anatomy, how these films are framed, and rough guesses at typical grey levels.

**Idea.** A normal child's film has dark, well-aerated lungs with crisp ribs, heart borders and diaphragm. Pneumonia turns the lung zones smooth mid-grey and softens those borders. I also use one non-medical cue: as I recall this public paediatric dataset, pneumonia films are more "landscape" than normal films, so padding to a square leaves thicker black bars above and below. This is an acquisition artefact, not pathology, and if the held-out set is framed differently it becomes noise.

**conv1 (16 filters, 5×5).**
- **Filter 0:** Gaussian blur, giving local brightness.
- **Filter 1:** "pure black" detector, relu(1 − 25·blur), which fires only on padding bars or burnt-out background.
- **Filters 2, 3, 13:** soft "darker than t" detectors at t = 0.44, 0.30 and 0.58.
- **Filters 4, 15:** "brighter than t" detectors at 0.62 and 0.80.
- **Filters 5–8:** directed edge detectors (bright below, above, right, left), scaled so a step of height h gives about h.
- **Filters 9, 10:** bright and dark centre-surround blobs.
- **Filters 11, 12, 14:** bright horizontal ridge (rib-like), bright vertical ridge, dark horizontal ridge.

**conv2 (22 channels used, the rest zero).**
- **Channel 0:** smoothed brightness.
- **Channel 1:** solid black area, lightly eroded.
- **Channels 2, 3, 7:** "dark but not black" at the three thresholds, meaning aerated lung with bars and background removed.
- **Channel 4:** mid-grey "haze" band (about 0.28–0.78, flat between 0.44 and 0.62), built as 1 − dark − bright.
- **Channels 5, 6:** bright and very bright area.
- **Channels 8, 9:** horizontal and vertical edge energy, suppressed next to black so bar edges don't count.
- **Channels 10–13:** the four directed edges separately.
- **Channel 14:** strong edges only (thresholded), meaning sharp heart, diaphragm and mediastinal borders.
- **Channels 15–19:** ridge and blob energies (only the horizontal rib ridge gets weight).
- **Channel 20:** "crisp ribs over dark lung", a soft AND of horizontal edges and darkness.
- **Channel 21:** "smooth mid-grey", the haze band with no edges nearby, which is what consolidation looks like.

**Final layer.**
- **Central four cells** (rows 1–2, columns 1–2; medial lungs, heart, diaphragm): positive weight on brightness, haze and smooth haze; negative weight on aerated-dark area, edge energy, strong borders and crisp ribs. The diaphragm edge (bright below) gets extra negative weight in row 2. The right mediastinal border and left heart border get extra negative weight in their expected cells.
- **Lateral cells in rows 1–2** (lateral lung and chest wall): the same signs at about a third of the weight. Only the edge direction that points from lung to chest wall is used, which also avoids the zero-padding artefact at the image border.
- **Bottom row, mainly the two centre cells:** positive weight on black area and negative weight on brightness. The abdomen is bright there, so black means padding bar. The negative brightness weights also make the brightness template sum to zero, which cancels overall exposure offsets.
- **Top centre cells:** a small positive weight on black only, because black beside the neck confuses the bar measurement there.

**Bias.** I estimated each feature for a typical normal film and a florid pneumonia film. That gave a pre-bias logit of about −2 for normal and about +7 for pneumonia, with a midpoint near +2.5. I set the bias to −2.0, deliberately on the pneumonia side of the midpoint, because pneumonia is the majority class and many real cases are subtler than my "florid" estimate. This calibration is the least certain part, so accuracy at P = 0.5 is a gamble in a way AUROC is not.

**Predicted AUROC.** About 0.85, plausibly anywhere from 0.75 to 0.92. I expect accuracy at 0.5 of roughly 75–80%, with sensitivity higher than specificity.

```python
# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    # ---------------------------------------------------------------- helpers
    def gauss2d(sigma):
        k = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                y, x = i - 2, j - 2
                k[i, j] = math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        return k / k.sum()

    def pos_norm(k):
        # scale so that positive lobe sums to 1 (step of height h -> response ~h)
        return k / k[k > 0].sum()

    G = gauss2d(1.2)

    # derivative-of-Gaussian edge kernels
    dy = np.zeros((5, 5), dtype=np.float64)
    dx = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            y, x = i - 2, j - 2
            g = math.exp(-(x * x + y * y) / (2.0 * 1.2 * 1.2))
            dy[i, j] = y * g      # positive on lower rows -> "bright below"
            dx[i, j] = x * g      # positive on right cols -> "bright right"
    dy = pos_norm(dy)
    dx = pos_norm(dx)

    # centre-surround (difference of Gaussians), zero-sum
    dog = gauss2d(0.7) - gauss2d(2.0)
    dog = dog - dog.mean()
    dog = pos_norm(dog)

    # ridge kernels (zero-sum along the profile direction)
    prof = [-1.0, 0.5, 1.0, 0.5, -1.0]
    hr = np.zeros((5, 5), dtype=np.float64)   # horizontal bright ridge (rib-like)
    vr = np.zeros((5, 5), dtype=np.float64)   # vertical bright ridge
    for i in range(5):
        for j in range(5):
            hr[i, j] = prof[i] * math.exp(-((j - 2) ** 2) / (2.0 * 1.5 * 1.5))
            vr[i, j] = prof[j] * math.exp(-((i - 2) ** 2) / (2.0 * 1.5 * 1.5))
    hr = pos_norm(hr)
    vr = pos_norm(vr)

    # ---------------------------------------------------------------- conv1
    W1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    T_D_LO, T_D_MID, T_D_HI = 0.30, 0.44, 0.58   # darkness knots
    T_BR, T_VBR = 0.62, 0.80                     # brightness knots
    EDGE_BIAS = -0.02

    W1[0, 0] = G;                 b1[0] = 0.0                    # blur brightness
    W1[1, 0] = -25.0 * G;         b1[1] = 1.0                    # pure black (<0.04)
    W1[2, 0] = -G / T_D_MID;      b1[2] = 1.0                    # darker than 0.44
    W1[3, 0] = -G / T_D_LO;       b1[3] = 1.0                    # darker than 0.30
    W1[4, 0] = G / (1.0 - T_BR);  b1[4] = -T_BR / (1.0 - T_BR)   # brighter than 0.62
    W1[5, 0] = dy;                b1[5] = EDGE_BIAS              # edge, bright below
    W1[6, 0] = -dy;               b1[6] = EDGE_BIAS              # edge, bright above
    W1[7, 0] = dx;                b1[7] = EDGE_BIAS              # edge, bright right
    W1[8, 0] = -dx;               b1[8] = EDGE_BIAS              # edge, bright left
    W1[9, 0] = dog;               b1[9] = -0.01                  # bright blob / line
    W1[10, 0] = -dog;             b1[10] = -0.01                 # dark blob / line
    W1[11, 0] = hr;               b1[11] = -0.01                 # horizontal bright ridge
    W1[12, 0] = vr;               b1[12] = -0.01                 # vertical bright ridge
    W1[13, 0] = -G / T_D_HI;      b1[13] = 1.0                   # darker than 0.58
    W1[14, 0] = -hr;              b1[14] = -0.01                 # horizontal dark ridge
    W1[15, 0] = G / (1.0 - T_VBR); b1[15] = -T_VBR / (1.0 - T_VBR)  # very bright

    # ---------------------------------------------------------------- conv2
    W2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    S = np.ones((3, 3), dtype=np.float64) / 9.0      # 3x3 mean
    ONES = np.ones((3, 3), dtype=np.float64)
    C = np.zeros((3, 3), dtype=np.float64); C[1, 1] = 1.0   # centre tap

    def gate_black(c, strength=1.0):
        # suppress a channel anywhere near pure black (padding bars / background)
        W2[c, 1] += -strength * ONES

    # 0: smoothed brightness
    W2[0, 0] = S
    # 1: solid black area (lightly eroded)
    W2[1, 1] = ONES / 3.0; b2[1] = -2.0
    # 2: aerated lung: darker than 0.44 but not black
    W2[2, 2] = S; W2[2, 1] = -1.5 * S
    # 3: deeply dark lung: darker than 0.30 but not black
    W2[3, 3] = S; W2[3, 1] = -1.5 * S
    # 4: mid-grey "haze" band (0 at ~0.28, 1 on 0.44..0.62, 0 at ~0.78)
    W2[4, 2] = -2.8 * C; W2[4, 4] = -2.4 * C; b2[4] = 1.0
    # 5: bright area
    W2[5, 4] = S
    # 6: very bright area (spare, zero weight in fc)
    W2[6, 15] = S
    # 7: darker than 0.58 but not black
    W2[7, 13] = S; W2[7, 1] = -1.5 * S
    # 8: horizontal-edge energy (both polarities)
    W2[8, 5] = S; W2[8, 6] = S; gate_black(8)
    # 9: vertical-edge energy (both polarities)
    W2[9, 7] = S; W2[9, 8] = S; gate_black(9)
    # 10..13: directed edges
    W2[10, 5] = S; gate_black(10)     # bright below (diaphragm)
    W2[11, 6] = S; gate_black(11)     # bright above
    W2[12, 7] = S; gate_black(12)     # bright right
    W2[13, 8] = S; gate_black(13)     # bright left
    # 14: strong edges only (sharp heart / diaphragm / mediastinal borders)
    K = np.full((3, 3), 0.125, dtype=np.float64); K[1, 1] = 1.0
    for ch in (5, 6, 7, 8):
        W2[14, ch] = K
    gate_black(14); b2[14] = -0.10
    # 15..19: blob / ridge energies
    W2[15, 9] = S; gate_black(15)
    W2[16, 10] = S; gate_black(16)
    W2[17, 11] = S; gate_black(17)    # rib-like horizontal bright ridges
    W2[18, 12] = S; gate_black(18)
    W2[19, 14] = S; gate_black(19)
    # 20: crisp ribs over dark lung (soft AND of horizontal edges and darkness)
    W2[20, 5] = 4.0 * S; W2[20, 6] = 4.0 * S; W2[20, 2] = S
    gate_black(20); b2[20] = -0.5
    # 21: smooth mid-grey (haze band with no edges nearby) = consolidation-like
    W2[21, 2] = -2.8 * C; W2[21, 4] = -2.4 * C
    for ch in (5, 6, 7, 8):
        W2[21, ch] = -6.0 * S
    b2[21] = 1.0

    # ---------------------------------------------------------------- fc
    Wf = np.zeros((32, 4, 4), dtype=np.float64)   # [channel, row, col]

    CL = [(1, 1), (1, 2), (2, 1), (2, 2)]         # central lungs / heart
    CL_R1 = [(1, 1), (1, 2)]
    CL_R2 = [(2, 1), (2, 2)]
    LL = [(1, 0), (1, 3), (2, 0), (2, 3)]         # lateral lung / chest wall
    LL_LEFT = [(1, 0), (2, 0)]
    LL_RIGHT = [(1, 3), (2, 3)]
    TC = [(0, 1), (0, 2)]                         # top centre
    BC = [(3, 1), (3, 2)]                         # bottom centre (abdomen / bar)
    BK = [(3, 0), (3, 3)]                         # bottom corners

    def setw(ch, cells, w):
        for (r, c) in cells:
            Wf[ch, r, c] += w

    # brightness template (zero-sum: lungs positive, abdomen reference negative)
    setw(0, CL, 0.6); setw(0, LL, 0.2); setw(0, BC, -1.2); setw(0, BK, -0.4)
    # black padding bars (thicker in landscape-shaped films)
    setw(1, BC, 2.0); setw(1, BK, 0.5); setw(1, TC, 0.5)
    # aerated dark lung -> normal
    setw(2, CL_R1, -1.5); setw(2, CL_R2, -1.0); setw(2, LL, -0.4)
    setw(3, CL, -1.0); setw(3, LL, -0.3)
    setw(7, CL, -0.5)
    # mid-grey haze in lung zones -> pneumonia
    setw(4, CL, 0.8); setw(4, LL, 0.2)
    setw(21, CL, 0.6)
    # bright (dense) area in central zones -> slight pneumonia
    setw(5, CL, 0.3)
    # edge energy / sharp borders -> normal
    setw(8, CL, -2.0); setw(8, LL, -1.0)
    setw(9, CL, -2.0)
    setw(10, CL_R2, -2.0); setw(10, [(2, 0), (2, 3)], -1.0)   # diaphragm
    setw(12, LL_RIGHT, -2.0); setw(12, [(1, 1), (2, 1)], -1.0)  # bright-right borders
    setw(13, LL_LEFT, -2.0); setw(13, [(1, 2), (2, 2)], -1.0)   # bright-left borders
    setw(14, CL, -5.0)
    setw(17, CL, -1.5)
    setw(20, CL, -2.0); setw(20, LL, -0.7)

    fc_w = Wf.reshape(1, 512)
    fc_b = np.array([-2.0], dtype=np.float64)

    return {
        "conv1.weight": W1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": W2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
```