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

## What I saw in the 16 examples

- **Framing.** Almost every image is landscape, so there are pure-black bars of about 5–35 px at the top and bottom. The chest is centred: the right lung sits at roughly x 30–100, the left lung at x 125–190, and the lungs span y 50–180. The central 2 × 2 block of the 4 × 4 grid (rows 1–2, cols 1–2) is therefore always lung plus mediastinum and never padding or background, so most of my evidence is read there.
- **Normal films.** The gaps between ribs look dark (I estimate 0.2–0.25) against crisp ribs (about 0.5), with sharp heart borders and diaphragm.
- **Pneumonia films.** The gaps are grey (about 0.33–0.45), ribs are washed out, and heart or diaphragm borders are often lost (03, 06, 10, 15, 16). A few (01, 07, 09) look nearly normal and I expect to miss films like them.
- **A positioning cue.** In 7 of 8 normals a very bright chin or mandible sits at the top centre just under the black bar; in 0 of 8 pneumonias. This is not pathology, so I use it with a clipped, bounded weight.

I could not measure pixel values, so every threshold below is a visual estimate, and nothing was run or fitted.

## conv1 (5 × 5, stride 2)

Let m be a 5 × 5 binomial blur of the image (local mean).

| ch | filter | what it detects |
|---|---|---|
| 0 | m | local brightness |
| 1, 2, 3 | relu(0.36 − m), relu(0.44 − m), relu(0.56 − m) | darkness below three levels; after max-pooling these read the darkest spot in each block, i.e. the intercostal gap |
| 4 | relu(1 − m/0.06) | pure black (padding) |
| 5 | constant 1 | lets conv2 recognise the image border, where its zero padding makes the 3 × 3 sum less than 9 |
| 6, 7 | relu(m − 0.74), relu(m − 0.86) | very bright tissue |
| 8–15 | smoothed derivative filters, 4 orientations × 2 polarities | edges; a step of height c gives about c, and the sum of all eight divided by 2.5 is roughly gradient magnitude |

## conv2 (14 channels used, the other 18 are zero)

| ch | name | combination | meaning |
|---|---|---|---|
| 0 | DARK36 | channel 1 | aerated lung |
| 1 | DARK44 | channel 2 | softer version of the same |
| 2 | HAZE | relu(D56 − 2·D44) | darkest spot is mid-grey (0.32–0.56, peak 0.44): hazy lung |
| 3 | SOLID | relu(0.10 − mean 3 × 3 of D56) | no dark gap at all: mediastinum or consolidation |
| 4 | EDGE | relu(edge sum/2.5 − 0.03) | rib and border contrast, independent of overall brightness |
| 12 | EDGE2 | relu(edge sum/2.5 − 0.09) | strong edges only |
| 11 | CONJc | relu(2·edge + D36 − 0.24) | crisp ribs and dark gap in the same block |
| 6 | CONJ | CONJc, gated | same, for the lateral cells |
| 5 | EDGEG | EDGE, gated | edge energy for the lateral cells |
| 7 | RHB | vertical run of dark-left/bright-right edges, gated | right heart border, left chest wall |
| 8 | LHB | vertical run of bright-left/dark-right edges, gated | left heart border, right chest wall |
| 9 | DIA | horizontal run of dark-above/bright-below edges, gated | diaphragm, upper rib edges |
| 10 | JAW | relu(B74 − B86), clipped at 0.12 | chin cue |
| 13 | BRIGHT | channel 0 | exposure reference |

"Gated" means the channel is suppressed next to padding (black detector) and on the outermost ring of the image (constant-1 trick), so bar edges and zero-padding artefacts do not count as anatomy.

## Final layer

All weights below are multiplied by 0.6 in the file.

- **Central four cells (rows 1–2, cols 1–2):**
  - Dark-lung evidence is negative: DARK36 −6 to −7 (highest on the right lower zone, which the heart does not cover) and DARK44 −2.5.
  - Opacity evidence is positive: HAZE +7 and SOLID +2 to +6 (highest where the heart is not).
  - Contrast evidence is negative: EDGE −5, EDGE2 −3, CONJc −2.
  - BRIGHT −1.5, so a generally over-exposed film is not called pneumonia just for being bright.
- **Heart borders:** RHB −6 in column 1 and LHB −5/−6 in column 2, because sharp borders mean no silhouette sign.
- **Lateral cells (rows 1–2, cols 0 and 3):** CONJ −2.5, EDGEG −1, and the polarity-correct chest-wall edge −4. These are weaker because arms and background contaminate them.
-

## USER

Please send the complete file in one ```python code block that defines make_weights().

## FABLE52 (turn 1)

Here is the complete file. My previous message was cut off, so the remaining design points come first.

- **Diaphragm:** DIA is weighted −3 in row 2 and −2 in row 3, because a sharp diaphragm and crisp upper rib edges suggest a normal film.
- **Chin cue:** JAW is weighted −20 in the two top-centre cells only. It saturates at 0.12 per block, so its effect is bounded.
- **Bias:** I estimated by hand the logit of a typical normal film (about −7.2 after scaling) and a typical pneumonia film (about −2.3). I set the bias to +4.3, slightly on the pneumonia side of the midpoint. This is a visual estimate, so accuracy at P = 0.5 is much less certain than the ranking.
- **Two refinements to the earlier tables:** HAZE uses a 3 × 3 mean so that ribs in a normal lung do not count as haze. The three border channels subtract half of the perpendicular edge energy so that oblique ribs do not count as heart border or diaphragm.
- **Expected AUROC:** about 0.80 on held-out films from the same hospital (plausible range 0.70–0.88) and about 0.65 on the other hospital. Nothing has been run, so these are guesses.

```python
# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return {name: array} with exactly the shapes required by WrittenCNN."""

    # ------------------------------------------------------------------
    # conv1 : [16, 1, 5, 5], stride 2, padding 2
    # ------------------------------------------------------------------
    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0       # binomial smoothing
    B = np.outer(b, b)                                   # 5x5 blur, sums to 1
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0      # derivative; a step of height c gives ~c

    Gx = np.outer(b, d)      # positive when brighter to the RIGHT (dark-left / bright-right)
    Gy = np.outer(d, b)      # positive when brighter BELOW       (dark-above / bright-below)
    s = 1.0 / math.sqrt(2.0)
    D1 = (Gx + Gy) * s       # diagonal gradient (towards lower-right)
    D2 = (Gx - Gy) * s       # diagonal gradient (towards upper-right)

    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    # 0: local mean brightness m
    w1[0, 0] = B
    b1[0] = 0.0
    # 1,2,3: darkness below 0.36 / 0.44 / 0.56
    w1[1, 0] = -B
    b1[1] = 0.36
    w1[2, 0] = -B
    b1[2] = 0.44
    w1[3, 0] = -B
    b1[3] = 0.56
    # 4: pure black (padding) detector: relu(1 - m/0.06)
    w1[4, 0] = -B / 0.06
    b1[4] = 1.0
    # 5: constant 1 (lets conv2 see the image border through its zero padding)
    w1[5, 0] = 0.0
    b1[5] = 1.0
    # 6,7: very bright tissue
    w1[6, 0] = B
    b1[6] = -0.74
    w1[7, 0] = B
    b1[7] = -0.86
    # 8..15: oriented edges, 4 orientations x 2 polarities
    w1[8, 0] = Gx        # dark-left / bright-right
    w1[9, 0] = -Gx       # bright-left / dark-right
    w1[10, 0] = Gy       # dark-above / bright-below
    w1[11, 0] = -Gy      # bright-above / dark-below
    w1[12, 0] = D1
    w1[13, 0] = -D1
    w1[14, 0] = D2
    w1[15, 0] = -D2

    # ------------------------------------------------------------------
    # conv2 : [32, 16, 3, 3], stride 1, padding 1
    # ------------------------------------------------------------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    EDGE_CH = [8, 9, 10, 11, 12, 13, 14, 15]
    INV = 1.0 / 2.5          # sum of the eight edge channels / 2.5 ~ gradient magnitude

    def gate(k):
        # suppress next to black padding and on the outermost ring of the map
        w2[k, 4, :, :] -= 2.0          # black detector anywhere in the 3x3
        w2[k, 5, :, :] += 1.0          # constant channel: 3x3 sum is 9 inside, <9 at border
        b2[k] -= 9.0

    # 0: DARK36  (aerated lung)
    w2[0, 1, 1, 1] = 1.0
    # 1: DARK44  (softer version)
    w2[1, 2, 1, 1] = 1.0
    # 2: HAZE = relu(mean3x3(D56) - 2*mean3x3(D44)): mid-grey lung, ribs do not trigger it
    w2[2, 3, :, :] = 1.0 / 9.0
    w2[2, 2, :, :] = -2.0 / 9.0
    # 3: SOLID = relu(0.10 - mean3x3(D56)): no dark gap at all
    w2[3, 3, :, :] = -1.0 / 9.0
    b2[3] = 0.10
    # 4: EDGE = relu(edge_sum/2.5 - 0.03)
    for c in EDGE_CH:
        w2[4, c, 1, 1] = INV
    b2[4] = -0.03
    # 5: EDGEG = EDGE, gated (for lateral cells)
    for c in EDGE_CH:
        w2[5, c, 1, 1] = INV
    b2[5] = -0.03
    gate(5)
    # 6: CONJ = relu(2*edge + D36 - 0.24), gated (for lateral cells)
    for c in EDGE_CH:
        w2[6, c, 1, 1] = 2.0 * INV
    w2[6, 1, 1, 1] = 1.0
    b2[6] = -0.24
    gate(6)
    # 7: RHB = vertical run of dark-left/bright-right edges, minus horizontal-edge energy, gated
    w2[7, 8, :, 1] = 1.0 / 3.0
    w2[7, 10, :, 1] = -0.5 / 3.0
    w2[7, 11, :, 1] = -0.5 / 3.0
    b2[7] = -0.04
    gate(7)
    # 8: LHB = vertical run of bright-left/dark-right edges, minus horizontal-edge energy, gated
    w2[8, 9, :, 1] = 1.0 / 3.0
    w2[8, 10, :, 1] = -0.5 / 3.0
    w2[8, 11, :, 1] = -0.5 / 3.0
    b2[8] = -0.04
    gate(8)
    # 9: DIA = horizontal run of dark-above/bright-below edges, minus vertical-edge energy, gated
    w2[9, 10, 1, :] = 1.0 / 3.0
    w2[9, 8, 1, :] = -0.5 / 3.0
    w2[9, 9, 1, :] = -0.5 / 3.0
    b2[9] = -0.04
    gate(9)
    # 10: JAW = relu(B74 - B86), saturates at 0.12
    w2[10, 6, 1, 1] = 1.0
    w2[10, 7, 1, 1] = -1.0
    # 11: CONJc = relu(2*edge + D36 - 0.24), ungated (central cells)
    for c in EDGE_CH:
        w2[11, c, 1, 1] = 2.0 * INV
    w2[11, 1, 1, 1] = 1.0
    b2[11] = -0.24
    # 12: EDGE2 = relu(edge_sum/2.5 - 0.09): strong edges only
    for c in EDGE_CH:
        w2[12, c, 1, 1] = INV
    b2[12] = -0.09
    # 13: BRIGHT = local brightness (exposure reference)
    w2[13, 0, 1, 1] = 1.0
    # channels 14..31 stay zero

    # ------------------------------------------------------------------
    # fc : [1, 512], index = channel*16 + row*4 + col
    # ------------------------------------------------------------------
    F = np.zeros((32, 4, 4), dtype=np.float64)
    central = [(1, 1), (1, 2), (2, 1), (2, 2)]

    # dark, aerated lung -> normal
    F[0, 1, 1] = -6.5
    F[0, 1, 2] = -6.5
    F[0, 2, 1] = -7.0      # right lower zone: not covered by the heart
    F[0, 2, 2] = -6.0      # left lower zone: partly heart
    for (r, c) in central:
        F[1, r, c] = -2.5      # DARK44
        F[2, r, c] = 7.0       # HAZE
        F[4, r, c] = -5.0      # EDGE
        F[12, r, c] = -3.0     # EDGE2
        F[11, r, c] = -2.0     # CONJc
        F[13, r, c] = -1.5     # BRIGHT (exposure reference)

    # SOLID: highest where the heart is not
    F[3, 1, 1] = 6.0
    F[3, 1, 2] = 5.0
    F[3, 2, 1] = 4.0
    F[3, 2, 2] = 2.0

    # heart borders: sharp border -> normal (no silhouette sign)
    F[7, 1, 1] = -6.0
    F[7, 2, 1] = -6.0
    F[8, 1, 2] = -5.0
    F[8, 2, 2] = -6.0

    # lateral cells (rows 1-2, cols 0 and 3)
    for r in (1, 2):
        for c in (0, 3):
            F[6, r, c] = -2.5      # CONJ (gated)
            F[5, r, c] = -1.0      # EDGEG (gated)
        F[8, r, 0] = -4.0          # right chest wall: bright-left / dark-right
        F[7, r, 3] = -4.0          # left chest wall: dark-left / bright-right

    # diaphragm / upper rib edges
    for c in range(4):
        F[9, 2, c] = -3.0
        F[9, 3, c] = -2.0

    # chin / mandible cue, top centre only, bounded by the 0.12 clip
    F[10, 0, 1] = -20.0
    F[10, 0, 2] = -20.0

    SCALE = 0.6
    fc_w = (F * SCALE).reshape(1, 512)
    fc_b = np.array([4.3], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
```