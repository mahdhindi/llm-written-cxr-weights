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

## ASTRA (turn 0)

```python
# weights_zeroshot.py
"""
The main comparison is between areas of relatively lucent lung and areas of
intermediate opacity. I don't count either black pixels or the whitest pixels
as good evidence of air-space disease. I use texture as secondary evidence;
a sharply drawn rib traversing dark lung is quite different from an island
of increased opacity with no preferred orientation.

First convolution, by output number:
  0-7  All see the same softly smoothed gray level, at eight different
       thresholds. After ReLU these are hinges. A weighted sum can implement
       a ramp, plateau, or window in gray level. Importantly, max pooling
       these eight maps selects the SAME local maximum gray level for all
       the hinges, since each is nondecreasing.
  8-11 Bright thin ridges running horizontally, sloping down to the right,
       sloping up to the right, and vertically, respectively.
 12-13 Small light centers on darker surrounds, and the reverse.
    14 Darkness (one minus smoothed intensity). Its max pool retains a local
       *minimum* intensity, rather than the maximum retained by channel 0.
    15 Narrow horizontal troughs, the dark counterpart to filter 8.

Second convolution:
     0 Nonblack image support.
  1, 2 A dark-lung gray-level window and a broader hazy-tissue window.
  3, 4 Positive and negative exposure departures from 0.60, with the dark
       departure turned off again in near-black regions.
     5 Dense tissue, to retain some response to frank white consolidation.
  6, 7 Residual dark and hazy window responses after subtracting a measure
       of detail. These allow the readout to partially discount completely
       featureless responses (which might be background or soft tissue).
  8-11 The four fine ridges, each inhibited by competing orientations to
       favor a definite line rather than a spot.
 12-15 Similar, coarser ridges based on comparing a neighborhood to two
       opposed neighbors across the ridge.
 16-17 Fine light and dark spots, with a discount for lines.
 18-19 Larger light islands and dark holes relative to an eight-neighbor
       surround. The light-island detector discounts fine rib structure.
    20 Short-range max-minus-min contrast.
    21 Horizontal intercostal trough detail.
 22-23 Sustained brightening to the right and to the left, respectively.
    24 Sustained brightening going down, as at a diaphragm.
    25 Elevated intensity *floor*: even the darker samples in a patch have
       intermediate opacity. Very white tissue is discounted.
 26-31 Unused. Many of the texture channels discount extremes of gray level.

Readout:
  The two middle grid rows carry most of the score, in all four columns but
  particularly the two inner columns. Outer columns can contain chest wall
  or background. The lower inner cell on the image right is discounted for
  heart shadow. In this grid, lucency lowers the score and intermediate
  opacity raises it. Sharp rib/interspace detail, dark holes and strong
  short-range contrast lower it; light islands and less rib-like vertical
  or punctate markings raise it. The inner columns separately get a small
  negative vote for sharp borders of the expected sign at the mediastinum;
  lower cells get one for a distinct diaphragm. These are weak votes since
  pneumonia need not obscure either border.
  Top and bottom rows, especially their inner columns, supply a rough
  exposure reference from outside the main lung fields: a light film needs
  more lung brightness to earn the same score. A modest nonblack-support
  term allows for variation in projection/framing, rather than treating a
  largely padded outer row as an ordinary tissue sample.

Bias: the readout subtracts a hand-estimated typical response for each
  feature (implemented in the single FC bias) and adds half the log prior
  odds from the stated development prevalence. I shrink that prior because
  neither prevalence transfer nor score calibration is assured.

My speculative AUROC prediction is about 0.75. In particular, exposure,
positioning and age-related differences can look like changes in aeration.
This is a heuristic score, not a clinically calibrated probability.
"""

import numpy as np
import math


def make_weights():
    """Return {name: array} with exactly the shapes of WrittenCNN."""
    w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b = np.zeros(16)
    v = np.zeros((32, 16, 3, 3), dtype=np.float64)
    d = np.zeros(32)
    f = np.zeros((32, 4, 4))

    y, x = np.mgrid[-2:3, -2:3]

    def gauss(sigma):
        a = np.exp(-(x*x + y*y) / (2*sigma*sigma))
        return a / a.sum()

    def contrast(a):
        a = a - a.mean()
        return a / np.maximum(a, 0).sum()

    smooth = gauss(1.20)
    knots = np.array([0., .04, .12, .27, .44, .60, .78, .94])
    for i, t in enumerate(knots):
        w[i, 0] = smooth
        b[i] = -t
    for j, angle in enumerate([0., 30., -30., 90.]):
        u = math.radians(angle)
        along = x*math.cos(u) + y*math.sin(u)
        across = -x*math.sin(u) + y*math.cos(u)
        envelope = np.exp(-along**2 / (2*2.0**2))
        line = envelope * np.exp(-across**2 / (2*.62**2))
        wide = envelope * np.exp(-across**2 / (2*1.85**2))
        w[8+j, 0] = contrast(line/line.sum() - wide/wide.sum())
    w[12, 0] = contrast(gauss(.63) - gauss(1.65))
    w[13, 0] = -w[12, 0]
    w[14, 0] = -smooth
    b[14] = 1.
    w[15, 0] = -w[8, 0]

    avg = np.array([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.
    ctr = np.zeros((3, 3))
    ctr[1, 1] = 1.

    # Add a piecewise-linear lookup of local smoothed intensity. Extend
    # constantly above the last knot. All tables here start at zero or
    # include their constant term explicitly in d.
    def table(o, values, kernel=avg, gain=1.):
        values = np.asarray(values, dtype=float)
        slopes = np.r_[np.diff(values) / np.diff(knots), 0.]
        increments = np.diff(np.r_[0., slopes])
        v[o, :8] += gain * increments[:, None, None] * kernel
        d[o] += gain * values[0] * kernel.sum()

    dark = [0., .02, .72, 1., .58, .02, 0., 0.]
    haze = [0., 0., 0., .03, .38, 1., .68, .04]
    table(0, [0., .58, 1., 1., 1., 1., 1., 1.])
    table(1, dark)
    table(2, haze)
    table(3, [0., 0., 0., 0., 0., 0., .18, .34])
    table(4, [0., .01, .12, .23, .16, 0., 0., 0.])
    table(5, [0., 0., 0., 0., 0., .04, .72, .95])
    table(6, dark)
    table(7, haze)
    for o in (6, 7):
        for i in range(8, 12):
            v[o, i] -= 2.4 * avg
        for i in (12, 13):
            v[o, i] -= 3.5 * avg

    gate = [.055, .045, .012, 0., 0., 0., .016, .075]
    for j, (dy, dx) in enumerate([(1, 0), (1, -1), (1, 1), (0, 1)]):
        o = 8+j
        v[o, 8:12] -= .22 * avg
        v[o, 8+j] += 1.22 * avg
        table(o, gate, gain=-1.)
        d[o] -= .002

        o = 12+j
        v[o, 0] += ctr
        v[o, 0, 1+dy, 1+dx] -= .5
        v[o, 0, 1-dy, 1-dx] -= .5
        table(o, gate, gain=-1.)
        d[o] -= .010

    v[16, 12] = avg
    v[16, 8:12] -= .17 * avg
    v[17, 13] = avg
    v[17, 15] -= .35 * avg
    for o in (16, 17):
        table(o, gate, gain=-.7)
        d[o] -= .002

    surround = np.ones((3, 3)) / 8.
    surround[1, 1] = 0.
    v[18, 0] = ctr - surround
    v[19, 0] = surround - ctr
    v[18, 8:11] -= .14 * avg
    for o in (18, 19):
        table(o, gate, gain=-1.)
        d[o] -= .009

    # h[0] + h[14] - 1 = local intensity range (first pool).
    v[20, 0] = avg
    v[20, 14] = avg
    d[20] = -1.012
    v[21, 15] = avg
    table(20, gate, gain=-1.)
    table(21, gate, gain=-1.)

    grad_x = np.outer([.25, .5, .25], [-1., 0., 1.])
    for o, mask in ((22, grad_x), (23, -grad_x), (24, grad_x.T)):
        v[o, 0] = mask
        d[o] = -.045
        table(o, gate, gain=-.7)

    v[25, 14] = -avg
    d[25] = 1. - .38
    table(25, [0., 0., 0., 0., 0., 0., .20, .56], gain=-1.)

    def grid(rows):
        a = np.array(rows, dtype=float)
        return a / a.sum()

    lung = grid([[0, 0, 0, 0],
                 [.46, 1.00, .93, .46],
                 [.60, 1.13, .77, .60],
                 [0, .05, .04, 0]])
    reference = grid([[.20, .92, .92, .20],
                      [0, 0, 0, 0],
                      [0, 0, 0, 0],
                      [.13, 1., 1., .13]])
    medial_l = grid([[0, 0, 0, 0], [0, .85, 0, 0],
                     [0, 1., 0, 0], [0, 0, 0, 0]])
    medial_r = medial_l[:, ::-1]
    base = grid([[0, 0, 0, 0], [0, 0, 0, 0],
                 [.28, 1., .82, .28], [.08, .22, .20, .08]])

    offset = .5 * math.log(3.)

    def vote(o, region, strength, typical):
        nonlocal offset
        f[o] += strength * region
        offset -= strength * typical * region.sum()

    vote(0, reference, 2.6, .55)
    vote(1, lung, -6.4, .46)
    vote(2, lung, 4.6, .49)
    vote(3, reference, -11.0, .076)
    vote(4, reference, 8.0, .025)
    vote(5, lung, .90, .24)
    vote(6, lung, 2.0, .21)
    vote(7, lung, -1.45, .25)
    for j, strength in enumerate([-4.5, -3.0, -3.0, 2.0]):
        vote(8+j, lung, strength, .022)
    for j, strength in enumerate([-2.7, -1.9, -1.9, 1.4]):
        vote(12+j, lung, strength, .033)
    vote(16, lung, 3.0, .013)
    vote(17, lung, -1.8, .015)
    vote(18, lung, 5.0, .022)
    vote(19, lung, -4.0, .032)
    vote(20, lung, -2.5, .049)
    vote(21, lung, -2.0, .024)
    vote(22, medial_l, -1.8, .066)
    vote(23, medial_r, -1.8, .066)
    vote(24, base, -1.8, .069)
    vote(25, lung, 3.2, .094)

    return {
        "conv1.weight": w.astype(np.float32),
        "conv1.bias": b.astype(np.float32),
        "conv2.weight": v.astype(np.float32),
        "conv2.bias": d.astype(np.float32),
        "fc.weight": f.reshape(1, 512).astype(np.float32),
        "fc.bias": np.array([offset], dtype=np.float32),
    }
```