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
Design: look for loss of aerated lung, with smaller contributions from haze
and from changes in the pattern of lung markings. A white pixel alone is not
very informative: it might be a rib, or the whole film might be light.

conv1, in channel order:
  0,1    Locally smoothed gray and its complement. Max pooling on these two
         gives access to both a local high and a local low gray value.
  2-5    Bright thin ridges running horizontally, vertically, down-right
         and up-right, respectively.
  6,7    Small bright spots and small dark spots relative to their surrounds.
  8-11   Steps getting brighter rightward, leftward, downward and upward.
  12,13  Excursions below a low gray level and above a high gray level.
  14,15  Bright ridges tilted just below and just above horizontal, for ribs.

conv2: most channels come in pairs. They measure the same quantity with two
different thresholds. Subtracting the higher hinge from the lower in the
readout gives a ramp that saturates. The two max pools do not prevent this:
the two increasing hinges attain their maxima at the same peak value.

  0-3    Two ramps on a smoothed local brightness floor, combined into a
         soft band for aeration. It gives little credit to black padding,
         much credit to lung-gray, and little to dense tissue.
  4,5    Sustained increased density, using the floor rather than the peak
         so that one bright rib is less effective.
  6,7    High end of the local brightness distribution, an exposure reference.
  8,9    Haze: elevated floor not accounted for by sharp edges.
  10-13  Bright mounds and dark gaps at a scale larger than conv1 spots.
  14,15  Broader roughly vertical bright markings.
  16,17  Fine vertical/diagonal markings, discounting horizontal ridges.
  18,19  Fine rib-like, near-horizontal markings.
  20,21  Fine mixed bright/dark mottling. For the fine texture cues there
         is a penalty for readings from very black or very bright regions.
  22-25  Another aeration band, this time looking for a *pocket* of lucency
         in the pooling window rather than requiring lucency throughout it.
  26,27  A signed gray-level reference: nearly black contributes zero;
         occupied soft tissue contributes brightness relative to a pivot.
  28,29  Broader horizontal bands, a counterweight to vertical markings.
  30,31  A step from darker above to brighter below, a weak cue for a
         delineated lung base in the inferior cells.

Readout: the matrices below specify the relative weight of every grid cell.
Density and haze count for pneumonia; both aeration measures count against.
These have most weight in the middle two rows, including some lateral lung,
with less in the inferior patient-left inner cell due to the heart. Mounds,
gaps, off-horizontal ridges and mottling count weakly for patchy/marking-rich
disease, especially around the hila. Rib-like structure counts weakly the
other way, with more lateral weight. The basal step has negative weight only
inferiorly. Both gray-level references are subtracted, sampling more projected
soft tissue, to partly offset changes of exposure unrelated to lung disease.

Bias: start at the stated development prior's log odds, then subtract the
contributions expected for a reference film. The reference feature amounts
in the code are hand estimates, not measured averages. Neither calibration
nor a diagnostic operating point can be established this way.

My speculative held-out AUROC prediction is 0.70. Positioning, inspiration
and gray-level variation are major uncertainties.
"""

import numpy as np
import math


def make_weights():
    """Return the six parameter arrays, in PyTorch cross-correlation order."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)
    fc = np.zeros((32, 4, 4), dtype=np.float64)
    bias = math.log(3.0)

    y, x = np.mgrid[-2:3, -2:3]

    def unit(a):
        return a / np.sum(a)

    def contrast(a):
        z = a - a.mean()
        return z / np.maximum(z, 0).sum()

    def gauss(sd):
        return unit(np.exp(-(x*x + y*y) / (2 * sd*sd)))

    def ridge(deg):
        angle = math.radians(deg)
        t = x * math.cos(angle) + y * math.sin(angle)
        n = y * math.cos(angle) - x * math.sin(angle)
        along = np.exp(-0.5 * (t / 1.65)**2)
        narrow = unit(along * np.exp(-0.5 * (n / 0.58)**2))
        broad = unit(along * np.exp(-0.5 * (n / 1.65)**2))
        return contrast(narrow - broad)

    g = gauss(1.08)
    w1[0, 0] = g
    w1[1, 0] = -g
    b1[1] = 1.
    for ch, deg in [(2, 0), (3, 90), (4, 45), (5, -45),
                    (14, 20), (15, -20)]:
        w1[ch, 0] = ridge(deg)
    spot = contrast(gauss(.72) - gauss(1.65))
    w1[6, 0], w1[7, 0] = spot, -spot
    dx, dy = contrast(x * g), contrast(y * g)
    w1[8, 0], w1[9, 0] = dx, -dx
    w1[10, 0], w1[11, 0] = dy, -dy
    w1[12, 0], b1[12] = -g, .105
    w1[13, 0], b1[13] = g, -.585

    lung = unit(np.array([
        [.01, .08, .07, .01],
        [.44, 1.0, .96, .43],
        [.52, 1.05, .62, .48],
        [.035, .12, .06, .035]]))
    hilar = unit(np.array([
        [.005, .04, .04, .005],
        [.25, 1., 1., .25],
        [.36, .90, .58, .34],
        [.015, .07, .04, .015]]))
    ribs = unit(np.array([
        [.01, .08, .08, .01],
        [.57, .85, .85, .57],
        [.61, .83, .54, .61],
        [.03, .08, .04, .03]]))
    high_ref = unit(np.array([
        [.025, .12, .12, .025],
        [.29, .64, .69, .29],
        [.36, .73, 1., .38],
        [.07, .42, .47, .07]]))
    tissue_ref = unit(np.array([
        [.03, .22, .22, .03],
        [.12, .15, .19, .12],
        [.17, .29, .86, .17],
        [.05, .85, .88, .05]]))
    basal = unit(np.array([
        [0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [.40, 1., .48, .38],
        [.15, .41, .23, .14]]))

    smooth = np.array([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.
    box = np.ones((3, 3)) / 9.
    avg = .55 * smooth + .45 * box
    mid = np.zeros((3, 3))
    mid[1, 1] = 1.

    def filt(parts):
        k = np.zeros((16, 3, 3))
        for ch, spatial in parts:
            k[ch] += spatial
        return k

    # w2 cross-correlations for a local intensity floor and ceiling.
    # The floor filter requires the additive constant 1.
    floor_k = filt([(1, -avg)])
    ceil_k = filt([(0, avg)])

    def hinge(i, k, offset, cut, gain, grid):
        w2[i] = k
        b2[i] = offset - cut
        fc[i] = gain * grid

    def ramp(i, k, offset, lo, hi, gain, grid):
        hinge(i, k, offset, lo, gain / (hi-lo), grid)
        hinge(i+1, k, offset, hi, -gain / (hi-lo), grid)

    def cue(i, k, offset, lo, hi, gain, grid, expected):
        nonlocal bias
        ramp(i, k, offset, lo, hi, gain, grid)
        bias -= gain * expected

    # Aeration band on the brightest neighborhood floor after max pooling.
    a = -5.4
    ramp(0, floor_k, 1., .018, .115, a, lung)
    ramp(2, floor_k, 1., .245, .635, -a, lung)
    bias -= a * .40

    cue(4, floor_k, 1., .315, .685, 4.3, lung, .44)
    cue(6, ceil_k, 0., .565, .925, -4.5, high_ref, .24)
    haze = floor_k.copy()
    for ch in (8, 9, 10, 11):
        haze[ch] -= .61 * avg
    cue(8, haze, 1., .315, .625, 2.5, lung, .32)

    # Apply a zero-sum stencil to an estimate halfway between the
    # local high and low. Its constant term cancels.
    def relief(stencil):
        return filt([(0, .5 * stencil), (1, -.5 * stencil)])

    annulus = unit(np.array([[.72, 1., .72],
                             [1., 0., 1.],
                             [.72, 1., .72]]))
    mound = relief(mid - annulus)

    def in_tissue(k, dark_penalty, light_penalty):
        k = k.copy()
        k[12] -= dark_penalty * smooth
        k[13] -= light_penalty * smooth
        return k

    cue(10, in_tissue(mound, .4, .14), 0., .008, .092,
        .85, hilar, .20)
    cue(12, in_tissue(-mound, .4, .14), 0., .009, .096,
        .40, hilar, .18)

    side = np.array([[-.125, .25, -.125],
                     [-.25, .5, -.25],
                     [-.125, .25, -.125]])
    cue(14, in_tissue(relief(side), .4, .15), 0., .010, .110,
        .90, hilar, .18)

    off_horizontal = filt([(3, .58*smooth), (4, .27*smooth),
                           (5, .27*smooth), (2, -.32*smooth)])
    cue(16, in_tissue(off_horizontal, .50, .18), 0., .006, .074,
        .85, hilar, .19)
    near_horizontal = filt([(2, .46*smooth), (14, .27*smooth),
                            (15, .27*smooth), (3, -.20*smooth)])
    cue(18, in_tissue(near_horizontal, .50, .18), 0., .006, .084,
        -1.00, ribs, .23)
    speckle = filt([(6, .58*avg), (7, .50*avg), (2, -.22*avg)])
    cue(20, in_tissue(speckle, .50, .19), 0., .006, .065,
        .48, hilar, .20)

    # Pool on darkness instead: a surviving dark interspace can now
    # register even with a nearby bright structure.
    pocket = filt([(1, .65*smooth + .35*mid)])
    p = -2.2
    ramp(22, pocket, 0., .535, .79, p, lung)
    ramp(24, pocket, 0., .90, .985, -p, lung)
    bias -= p * .31

    # Continuous function of the local high gray s: 0 below .05,
    # s-.56 above .20, with a linear segment connecting the two.
    ref_gain = -2.8
    slope = (.20 - .56) / (.20 - .05)
    hinge(26, ceil_k, 0., .05, ref_gain * slope, tissue_ref)
    hinge(27, ceil_k, 0., .20, ref_gain * (1.-slope), tissue_ref)
    bias -= ref_gain * .015

    cue(28, in_tissue(relief(side.T), .4, .15), 0., .010, .110,
        -.62, ribs, .24)
    inferior_step = np.array([[-.25, -.5, -.25],
                              [0., 0., 0.],
                              [.25, .5, .25]])
    cue(30, relief(inferior_step), 0., .035, .210,
        -.45, basal, .18)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
```