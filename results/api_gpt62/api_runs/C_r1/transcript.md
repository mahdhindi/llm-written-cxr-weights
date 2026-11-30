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

## ASTRA (turn 0)

```python
# weights_examples.py
#
# Design notes
# ------------
# In the contact sheet, the useful comparison isn't "white chest versus dark
# chest." The heart and diaphragm are bright in both classes. Several NORMAL
# examples (notably 04 and 08) have dark interspaces separated by distinct,
# curving rib shadows. In 07 and 10, parts of the lung field look filled in
# between ribs. But 09 still has quite dark lung, and 14 has visible central
# markings despite being NORMAL. I therefore use both regional gray level and
# the *kind* of local contrast: repeated light/dark bands count differently
# from isolated patches. I don't try to identify letters, tubes, or black bars.
#
# First convolution (channel numbers are zero-based):
#   0, 1: A small Gaussian average and its photographic negative. After max
#         pooling these give a light and a dark envelope of the same signal.
#   2/3, 4/5, 6/7, 8/9: Paired rising/falling edges. In order, they look
#         across horizontal, slash-diagonal, vertical, and backslash-diagonal
#         lines. Keeping both signs allows the next layer to look for the two
#         different boundaries of a single rib.
#   10-13: Thin bright lines in those same four orientations.
#   14, 15: Small bright and dark spots, with no preferred orientation.
#
# Second convolution:
#   0-5: Six thresholds on local gray level. Their final weighted sum draws
#        a piecewise-linear curve: nearly black is neutral, dark lung counts
#        against opacity, mid-gray counts for it, very bright tissue tapers
#        back toward neutral.
#   6/7, 8/9, 10/11, 12/13: Broad bright bands and dark troughs in each
#        orientation. These compare the center of a strip with its flanks at
#        a larger spacing than the first-layer line filters.
#   14-17: A rising edge on one flank and a falling edge on the other, with
#        a penalty for edges running across the putative band.
#   18-21: Thin bright lines supported along their length, discounting the
#        perpendicular line response and point-like detail.
#   22, 23: Coarser light/dark patches relative to their neighborhood. Sharp
#        edges and fine speckle reduce these responses. This is a modest
#        positive cue; patchiness alone is not specific for pneumonia.
#   24, 25: Two thresholds on a conservative density estimate that favors
#        the darker envelope and subtracts edge energy. Their difference
#        rewards filled-in interspaces, but saturates rather than giving
#        unlimited credit for dense heart or bone.
#   26-29: Edge energy that stands out relative to both the perpendicular
#        energy and the local brightness. These complement the band filters
#        where only one rib boundary is visible.
#   30, 31: Two thresholds whose difference estimates bright-tissue level for
#        a weak exposure reference.
#
# Readout: Rows 1 and 2 of the 4x4 grid vote on lung appearance. For density
# (0-5, 24-25) and patches (22-23), the inner columns get more weight because
# the outer ones often include air outside the child. In row 2, column 2 is
# downweighted relative to column 1 because of the heart. For organized bands
# (6-21, 26-29), lateral cells get a strong vote *against* pneumonia: the
# lateral ribs are informative even where absolute brightness is not. Pure
# vertical edges have little influence because of the body outline. Only the
# reference channels use row 3: high brightness in the inner two columns of
# rows 1-3 discounts some of the evidence from a generally bright film. Row 0
# is unused. The bias cancels a hypothetical borderline feature profile, given
# explicitly below in intensity-response units; it isn't a fitted prevalence.
#
# My AUROC guess is 0.74 on same-source held-out films and 0.64 at another
# hospital. These are guesses, not measurements. In particular, loss of rib
# contrast from acquisition technique can look like loss from airspace opacity.

import numpy as np


def make_weights():
    """Return the six fixed parameter arrays of WrittenCNN."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)
    fc = np.zeros((32, 4, 4), dtype=np.float64)

    def unit(a):
        return a / a.sum()

    def contrast(a):
        # A zero-DC filter with unit positive and unit negative lobe mass.
        a = a - a.mean()
        return a / np.maximum(a, 0.0).sum()

    y, x = np.mgrid[-2:3, -2:3]
    r2 = x*x + y*y
    lp = unit(np.exp(-0.5 * r2 / 1.08**2))
    w1[0, 0] = lp
    w1[1, 0] = -lp
    b1[1] = 1.0

    d = 0.5**0.5
    normals = [(1., 0.), (d, d), (0., 1.), (d, -d)]

    def axes(ygrid, xgrid, normal):
        ny, nx = normal
        return ny*ygrid + nx*xgrid, -nx*ygrid + ny*xgrid

    for j, n in enumerate(normals):
        u, t = axes(y, x, n)
        edge = contrast(u * np.exp(-0.5*((u/1.16)**2 + (t/1.55)**2)))
        w1[2 + 2*j, 0] = edge
        w1[3 + 2*j, 0] = -edge
        strip = unit(np.exp(-0.5*((u/0.64)**2 + (t/1.45)**2)))
        wide = unit(np.exp(-0.5*((u/1.75)**2 + (t/1.45)**2)))
        w1[10 + j, 0] = contrast(strip - wide)

    spot = contrast(unit(np.exp(-0.5*r2/0.62**2)) -
                    unit(np.exp(-0.5*r2/1.45**2)))
    w1[14, 0] = spot
    w1[15, 0] = -spot

    yy, xx = np.mgrid[-1:2, -1:2]
    q = unit(np.outer([1., 2., 1.], [1., 2., 1.]))

    def level(c, kernel, light=0.5):
        # light * local maximum + (1-light) * local minimum.
        w2[c, 0] += light * kernel
        w2[c, 1] -= (1.0 - light) * kernel
        b2[c] += (1.0 - light) * kernel.sum()

    def energy(c, j, kernel):
        # Magnitude from separately rectified and pooled signed responses.
        w2[c, 2 + 2*j] += kernel
        w2[c, 3 + 2*j] += kernel

    knots = np.array([0.035, 0.14, 0.29, 0.52, 0.67, 0.84])
    values = np.array([0.0, -0.85, -0.85, 0.55, 0.55, 0.0])
    for c, z in enumerate(knots):
        level(c, q)
        b2[c] -= z

    for j, n in enumerate(normals):
        u, t = axes(yy, xx, n)
        perp = (j + 2) % 4
        along = unit(np.exp(-0.5*((u/0.42)**2 + (t/1.2)**2)))
        surround = unit(np.exp(-0.5*((u/1.45)**2 + (t/1.2)**2)))
        band = contrast(along - surround)

        for s, sign in enumerate((1., -1.)):
            c = 6 + 2*j + s
            level(c, sign * band)
            b2[c] -= 0.016

        c = 14 + j
        near = unit(np.exp(-0.5*(((u + 0.82)/0.44)**2 + (t/1.2)**2)))
        far = near[::-1, ::-1]
        w2[c, 2 + 2*j] = 0.5 * near
        w2[c, 3 + 2*j] = 0.5 * far
        energy(c, perp, -0.20*q)
        b2[c] = -0.020

        c = 18 + j
        w2[c, 10 + j] += along
        w2[c, 10 + perp] -= 0.60*along
        w2[c, 14] -= 0.15*q
        w2[c, 15] -= 0.15*q
        b2[c] = -0.009

        c = 26 + j
        energy(c, j, q)
        energy(c, perp, -0.65*q)
        level(c, -0.075*q)
        b2[c] -= 0.004

    center = np.zeros((3, 3))
    center[1, 1] = 1.0
    patch = contrast(center - q)
    for c, sign in ((22, 1.), (23, -1.)):
        level(c, sign*patch)
        for j in range(4):
            energy(c, j, -(0.38/4)*q)
        w2[c, 14] -= 0.16*q
        w2[c, 15] -= 0.16*q
        b2[c] -= 0.010

    for c, z in ((24, 0.24), (25, 0.54)):
        level(c, q, light=0.15)
        for j in range(4):
            energy(c, j, -(1.5/4)*q)
        b2[c] -= z

    for c, z in ((30, 0.43), (31, 0.78)):
        level(c, q)
        b2[c] -= z

    density_cells = unit(np.array([
        [0.,   0.,   0.,   0.],
        [0.37, 1.00, 1.00, 0.37],
        [0.62, 0.90, 0.70, 0.62],
        [0.,   0.,   0.,   0.],
    ]))
    rib_cells = unit(np.array([
        [0.,   0.,   0.,   0.],
        [0.90, 0.70, 0.70, 0.90],
        [1.00, 0.78, 0.52, 1.00],
        [0.,   0.,   0.,   0.],
    ]))
    ref_cells = unit(np.array([
        [0., 0.,   0.,   0.],
        [0., 0.11, 0.11, 0.],
        [0., 0.22, 0.30, 0.],
        [0., 0.13, 0.13, 0.],
    ]))

    # A spline in hinge form. The shared pre-threshold signal means that
    # max pooling picks the same underlying peak for all six hinges.
    slopes = np.r_[0., np.diff(values)/np.diff(knots), 0.]
    for c, change in enumerate(np.diff(slopes)):
        fc[c] = 3.6 * change * density_cells

    for j, share in enumerate((0.43, 0.235, 0.10, 0.235)):
        area = share * rib_cells
        fc[6 + 2*j] = -11.0 * area
        fc[7 + 2*j] = -11.0 * area
        fc[14 + j] = -16.0 * area
        fc[18 + j] = -9.0 * area
        fc[26 + j] = -9.0 * area

    fc[22] = fc[23] = 4.0 * density_cells
    fc[24] = 3.6 * density_cells
    fc[25] = -fc[24]
    fc[30] = -1.8 * ref_cells
    fc[31] = -fc[30]

    # Assumed borderline spatial means, in readout order: gray-level score,
    # broad band + trough, edge pair, fine line, patch + trough, capped
    # smooth density, relative directional contrast, capped bright reference.
    neutral = (3.6*(-0.06) - 11.0*0.035 - 16.0*0.022 - 9.0*0.009
               + 4.0*0.014 + 3.6*0.155 - 9.0*0.012 - 1.8*0.14)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": np.array([-neutral], dtype=np.float32),
    }
```