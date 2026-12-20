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

Nothing here was run or tested. Every magnitude below is my estimate of typical pixel values, so the bias (and therefore accuracy at P = 0.5) is the least reliable part.

**Core ideas**

1. **Aerated lung is dark grey; pneumonic lung is hazier and brighter.** The main feature is how much of the lung cells is dark grey but not black.
2. **Consolidation blurs the heart and diaphragm borders (silhouette sign).** The second feature is the strength of coarse lung-to-heart, lung-to-diaphragm and lung-to-chest-wall edges, each with the polarity expected at that position.
3. **Padding bars as an acquisition cue.** As I recall this kind of paediatric dataset, pneumonia films tend to be wider and shorter than normal films, so they get thicker black bars at top and bottom. This is a shortcut, not radiology, and it only helps if the held-out set shares that property. I measure the pure-black fraction of the top and bottom rows.

**conv1 (16 filters; 5×5, stride 2)**

| Channels | Filter | Detects |
|---|---|---|
| 0 | Gaussian blur (σ = 1.2), bias 0 | Local brightness |
| 1–7 | Negative of the same Gaussian, bias t, for t = 0.04, 0.10, 0.18, 0.28, 0.38, 0.48, 0.58 | "Darkness ramps" relu(t − brightness) |
| 8–15 | Derivative-of-Gaussian edges at 0°, 45°, …, 315°, small negative bias | Fine edges (ribs, vessels, borders), half-wave rectified |

All the ramps are monotone functions of the same blur, so max-pooling keeps them consistent: each becomes relu(t − local minimum brightness). The local minimum picks the spaces between ribs. Any linear mix of the ramps is then an exact piecewise-linear function of local intensity, which lets the final layer build "dark grey but not black" bands. The t = 0.04 ramp alone detects pure black, i.e. the padding.

**conv2 (32 channels; only 12 are used, the rest are zero)**

- **Channels 0–6:** pass the seven darkness ramps through unchanged (centre tap 1).
- **Channels 7–10:** coarse Sobel edges on the pooled brightness map, about 8 px scale, with a 0.06 contrast margin and gain 4. They are bright-to-the-right, bright-to-the-left, bright-below and bright-above.
- **Channel 11:** the sum of the eight fine-edge channels minus a margin, a general crispness measure.

**Final layer (4×4 grid)**

- **Lung cells (rows 1–2).** Negative weight on a profile that is 0 for black, about −1 for intensity 0.10–0.28, and fades to 0 at 0.58. Central columns get weight 2.5 and lateral columns 1.4. More aerated lung pushes towards normal.
- **Bottom row.** Positive weight on the pure-black fraction: 2.5 for central cells, 1.25 for lateral. The top row gets less (1.0 and 0.4), because real background beside the neck contaminates it.
- **Coarse edges, negative weights (a crisp border pushes towards normal).**
  - Bright-to-the-right in column 1 (right heart border) and column 3 (left chest wall).
  - Bright-to-the-left in column 2 (left heart border) and column 0 (right chest wall).
  - Bright-below in row 2 (diaphragm).
  - Bright-above in row 1 centre (lung apex).
- **Fine-edge energy.** Small negative weight in the four central lung cells only, which avoids border and padding artefacts.

**Bias**

I estimated a typical normal and a typical pneumonia film:

| | Normal | Pneumonia |
|---|---|---|
| Lung local-minimum intensity | ≈ 0.27 | ≈ 0.40 |
| Padding bar height (of 224 px) | ≈ 19 px | ≈ 35 px |

The midpoint of the two estimated pre-bias logits is about −2.1. I set the bias to +2.4, which puts that midpoint slightly on the pneumonia side to reflect the prior.

**Expected AUROC:** about 0.85, plausibly anywhere from 0.75 to 0.92. I expect sensitivity and specificity at 0.5 to be unbalanced because the bias is a guess.

```python
# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    fw = np.zeros((1, 512), dtype=np.float64)
    fb = np.zeros(1, dtype=np.float64)

    # ---------------- conv1 ----------------
    sigma = 1.2
    g = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            y = i - 2
            x = j - 2
            g[i, j] = math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    g = g / g.sum()

    # channel 0: local brightness (Gaussian blur)
    c1w[0, 0] = g
    c1b[0] = 0.0

    # channels 1..7: darkness ramps relu(t - blur)
    T = [0.04, 0.10, 0.18, 0.28, 0.38, 0.48, 0.58]
    for k, t in enumerate(T):
        c1w[1 + k, 0] = -g
        c1b[1 + k] = t

    # channels 8..15: fine oriented edges (derivative of Gaussian), 8 directions
    for k in range(8):
        th = k * math.pi / 4.0
        e = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                y = i - 2
                x = j - 2
                e[i, j] = (x * math.cos(th) + y * math.sin(th)) * \
                    math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        e = e * (2.0 / np.abs(e).sum())   # unit step edge -> response ~1
        c1w[8 + k, 0] = e
        c1b[8 + k] = -0.02

    # ---------------- conv2 ----------------
    # channels 0..6: pass-through of the 7 darkness ramps
    for k in range(7):
        c2w[k, 1 + k, 1, 1] = 1.0

    # channels 7..10: coarse edges on the pooled brightness map
    gain = 4.0
    margin = 0.06
    sobx = np.array([[-1.0, 0.0, 1.0],
                     [-2.0, 0.0, 2.0],
                     [-1.0, 0.0, 1.0]]) / 4.0   # brighter to the right
    soby = sobx.T.copy()                        # brighter below
    c2w[7, 0] = gain * sobx      # Gx+ : dark -> bright going right
    c2w[8, 0] = -gain * sobx     # Gx- : bright -> dark going right
    c2w[9, 0] = gain * soby      # Gy+ : dark above, bright below
    c2w[10, 0] = -gain * soby    # Gy- : bright above, dark below
    for ch in (7, 8, 9, 10):
        c2b[ch] = -gain * margin

    # channel 11: fine edge energy (sum over 8 orientations)
    for k in range(8):
        c2w[11, 8 + k, 1, 1] = 1.0
    c2b[11] = -0.05

    # channels 12..31 unused (zero)

    # ---------------- fc ----------------
    def ramp_coefs(vals):
        # vals: desired function values at intensities [0] + T (8 numbers, last = 0);
        # function is 0 above T[-1].  Returns coefficients a_k such that
        # F(m) = sum_k a_k * relu(T[k] - m).
        knots = [0.0] + T
        K = len(T)
        slopes = []
        for k in range(1, K + 1):
            slopes.append((vals[k] - vals[k - 1]) / (knots[k] - knots[k - 1]))
        a = [0.0] * K
        for k in range(K, 0, -1):
            s_k = slopes[k - 1]
            s_next = slopes[k] if k < K else 0.0
            a[k - 1] = s_next - s_k
        return a

    def add_profile(row, col, weight, vals):
        a = ramp_coefs(vals)
        for k in range(len(T)):
            fw[0, k * 16 + row * 4 + col] += weight * a[k]

    def add(ch, row, col, w):
        fw[0, ch * 16 + row * 4 + col] += w

    # intensity:       0     .04    .10    .18    .28    .38    .48   .58
    lung_central = [0.0, -0.5, -1.0, -1.0, -0.85, -0.5, -0.2, 0.0]
    lung_lateral = [0.0,  0.0, -0.6, -1.0, -0.85, -0.5, -0.2, 0.0]
    black_only   = [1.0,  0.0,  0.0,  0.0,  0.0,   0.0,  0.0, 0.0]

    # aerated (dark-grey) lung -> normal
    for r in (1, 2):
        for c in (1, 2):
            add_profile(r, c, 2.5, lung_central)
        for c in (0, 3):
            add_profile(r, c, 1.4, lung_lateral)

    # padding-bar (pure black) fraction in top / bottom rows -> pneumonia
    for c in (1, 2):
        add_profile(3, c, 2.5, black_only)
        add_profile(0, c, 1.0, black_only)
    for c in (0, 3):
        add_profile(3, c, 1.25, black_only)
        add_profile(0, c, 0.4, black_only)

    # coarse anatomical borders (crisp, high contrast -> normal)
    w_c = -1.75
    w_l = -1.0
    for r in (1, 2):
        add(7, r, 1, w_c)   # right heart / mediastinal border: dark -> bright
        add(8, r, 2, w_c)   # left heart border: bright -> dark
        add(8, r, 0, w_l)   # right chest wall -> lung: bright -> dark
        add(7, r, 3, w_l)   # lung -> left chest wall: dark -> bright
    add(9, 2, 1, w_c)       # diaphragm: dark above, bright below
    add(9, 2, 2, w_c)
    add(9, 2, 0, w_l)
    add(9, 2, 3, w_l)
    add(10, 1, 1, -0.75)    # lung apex: bright above, dark below
    add(10, 1, 2, -0.75)

    # fine edge energy in central lung cells (crisp markings -> normal), weak
    for r in (1, 2):
        for c in (1, 2):
            add(11, r, c, -2.0)

    # bias: centres the estimated normal / pneumonia midpoint, tilted to the prior
    fb[0] = 2.4

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fw.astype(np.float32),
        "fc.bias": fb.astype(np.float32),
    }
```