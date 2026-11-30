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
#
# Design: estimate how much of the expected lung field still contains
# relatively dark air spaces, including the spaces *between* bright ribs.
# Supplement that estimate with a few local contrast measurements. These
# are image heuristics, not measurements of a segmented lung.
#
# First convolution (channel numbers start at zero):
#   0 is a smoothed intensity measurement; 1 is its photographic negative.
#     Max pooling these separately preserves both a high and a low reading.
#   2,3,4 look for thin bright ridges, horizontal and at +27 and -27
#     degrees to horizontal. 5,6,7 look for the corresponding dark grooves.
#     These orientations cover parts of the posterior and anterior rib arcs.
#   8,9 are the same ridge/groove measurements turned vertical.
#   10,11 look for a small round bright focus or dark hole, respectively.
#   12,13 measure rightward and leftward brightening across an edge;
#   14,15 measure downward and upward brightening.
#
# Second convolution: most measurements use a pair of channels. Subtracting
# two offset rectifiers in the readout makes a ramp with a flat top. This
# way one metal marker or one very high-contrast bone need not contribute
# in proportion to its full contrast. Pooling still works for these pairs:
# both rectifiers attain their maximum at the same underlying measurement.
#   0/1, 2/3, 4/5, 6/7 threshold the smoothed local low reading at four
#     levels. Together these give a soft intensity rank, with a separate
#     flag for near-black (possibly outside the body).
#   8/9 look for dark areas even when measured with the local HIGH reading:
#     a stricter test for a clear region than finding a dark trough.
#   10/11, 12/13, 14/15 look for rib-like texture at the three angles.
#     Each follows the bright response along the ridge and samples for
#     darker grooves on its flanks.
#   16/17 combine round and vertical detail, discounting the more usual
#     near-horizontal rib texture. This is weak evidence for lung markings.
#   18/19, 20/21 measure broad brightening to the right and to the left;
#     22/23 measure downward brightening. They look for contrast at the
#     interfaces of aerated lung with mediastinum and diaphragm.
#   24/25 look for a broader bright focus relative to its surround,
#     discounting thin ribs.
#   26/27 and 28/29 apply a lower and an upper brightness test to the same
#     contrast-penalized intensity. Their difference favors fairly smooth
#     mid-bright tissue, rather than very dense white objects.
#   30/31 measure local relief: light surroundings above a dark trough.
#
# Readout: the main mask uses rows 1 and 2 of the 4x4 grid, favoring
# columns 1 and 2 over the arms and lateral background. It gives less
# weight to the cardiac region in row 2, column 2. Increasing opacity,
# mid-bright haze and patchy detail raise the score; dark regions, rib
# definition and trough relief lower it. Near-black contributes a neutral
# rather than a strongly aerated reading. Central cells of rows 0 and 3
# provide a weak brightness reference for exposure, with near-black there
# treated as missing reference tissue. The interface tests have their
# own masks: inward brightening on each side and downward brightening in
# the lower half. There is no left-versus-right disease preference.
#
# Bias: start at log(3) for the stated prior, and center each contribution
# on a guessed intermediate-film value. These centers and the conversion
# to logit units are hand estimates, not a fitted probability calibration.
# My AUROC guess is 0.76, with substantial uncertainty, particularly about
# the variation in exposure, positioning and how subtle the pneumonias are.

import numpy as np
import math


def make_weights():
    """Return {name: array} with exactly the shapes required by WrittenCNN."""
    a = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b = np.zeros(16, dtype=np.float64)
    k = np.zeros((32, 16, 3, 3), dtype=np.float64)
    d = np.zeros(32, dtype=np.float64)
    f = np.zeros((32, 4, 4), dtype=np.float64)

    def unit(z):
        return z / z.sum()

    def contrast(z):
        # Unit response if the positive lobe sees white and the negative
        # lobe sees black; no response on a constant interior patch.
        z = z - z.mean()
        return z / np.maximum(z, 0).sum()

    y, x = np.mgrid[-2:3, -2:3].astype(np.float64)
    r2 = x*x + y*y
    a[0, 0] = unit(np.exp(-r2 / (2 * 1.12**2)))
    a[1, 0] = -a[0, 0]
    b[1] = 1.

    def stripe(deg):
        t = math.radians(deg)
        along = x*math.cos(t) + y*math.sin(t)
        across = -x*math.sin(t) + y*math.cos(t)
        env = np.exp(-along**2 / (2 * 1.65**2))
        core = unit(env * np.exp(-across**2 / (2 * .66**2)))
        surround = unit(env * np.exp(-across**2 / (2 * 1.85**2)))
        return contrast(core - surround)

    for j, deg in enumerate((0, 27, -27)):
        a[2+j, 0] = stripe(deg)
        a[5+j, 0] = -a[2+j, 0]
    a[8, 0] = stripe(90)
    a[9, 0] = -a[8, 0]
    a[10, 0] = contrast(unit(np.exp(-r2 / (2 * .78**2))) -
                         unit(np.exp(-r2 / (2 * 1.8**2))))
    a[11, 0] = -a[10, 0]
    a[12, 0] = contrast(x*np.exp(-r2 / (2 * 1.25**2)))
    a[13, 0] = -a[12, 0]
    a[14, 0] = a[12, 0].T
    a[15, 0] = -a[14, 0]

    g = np.outer([.25, .5, .25], [.25, .5, .25])
    e = np.zeros((3, 3))
    e[1, 1] = 1.

    def blank():
        return np.zeros((16, 3, 3), dtype=np.float64)

    def ramp(j, kernel, offset, lo, hi):
        # Pair difference = clip((measurement-lo)/(hi-lo), 0, 1).
        k[j] = kernel / (hi-lo)
        k[j+1] = k[j]
        d[j] = (offset-lo) / (hi-lo)
        d[j+1] = (offset-hi) / (hi-lo)

    # The signal here is minus the low intensity reading, i.e. h1 - 1.
    z = blank()
    z[1] = g
    for j, upper, lower in ((0, .080, .015), (2, .43, .23),
                            (4, .62, .39), (6, .80, .56)):
        ramp(j, z, -1., -upper, -lower)

    z = blank()
    z[0] = -g
    ramp(8, z, 0., -.49, -.28)

    for i, deg in enumerate((0, 27, -27)):
        z = blank()
        slope = math.tan(math.radians(deg))
        z[2+i, 1, 1] = .32
        for dx in (-1, 1):
            v = slope*dx
            z[2+i, 1, 1+dx] += .22*(1-abs(v))
            z[2+i, 1+int(np.sign(v)), 1+dx] += .22*abs(v)
        z[5+i, 0, 1] = .12
        z[5+i, 2, 1] = .12
        ramp(10+2*i, z, 0., .010, .095)

    z = blank()
    z[8] = .27*g
    z[9] = .17*g
    z[10] = .44*g
    z[11] = .18*g
    z[2:5] = -.10*g
    ramp(16, z, 0., .008, .084)

    # Average of the high and low paths approximates intensity without
    # consistently choosing the peaks of the ribs.
    lr = np.outer([.25, .50, .25], [-1., 0., 1.])
    for j, delta in ((18, lr), (20, -lr), (22, lr.T)):
        z = blank()
        z[0] = .50*delta
        z[1] = -.50*delta
        ramp(j, z, 0., .050, .245)

    z = blank()
    annulus = unit(np.ones((3, 3)) - e)
    z[0] = .5*(e-annulus)
    z[1] = -.5*(e-annulus)
    z[2:5] = -.10*g
    ramp(24, z, 0., .020, .105)

    z = blank()
    z[0] = .50*g
    z[1] = -.50*g
    z[12:16] = -.56*g
    ramp(26, z, .5, .35, .54)
    ramp(28, z, .5, .64, .82)

    z = blank()
    z[0] = annulus
    z[1] = e
    ramp(30, z, -1., .040, .175)

    roi = unit(np.array([[0., 0., 0., 0.],
                         [.075, .195, .19, .075],
                         [.075, .17, .14, .080],
                         [0., 0., 0., 0.]]))
    ref = np.array([[0., .18, .18, 0.],
                    [0., 0., 0., 0.],
                    [0., 0., 0., 0.],
                    [0., .32, .32, 0.]])
    bias = math.log(3.)

    def use(j, mask, gain, center):
        nonlocal bias
        f[j] += gain*mask
        f[j+1] -= gain*mask
        bias -= gain*center*mask.sum()

    # Rank = 1 - weighted dark fractions + a default value on black.
    for mask, gain, default, rank_center in (
            (roi, 12.5, .43, .575), (ref, -4.5, .83, .83)):
        bias += gain*(1.-rank_center)
        for j, frac in ((2, .50), (4, .37), (6, .13)):
            use(j, mask, -gain*frac, 0.)
        use(0, mask, gain*default, 0.)

    use(8, roi, -2.7, .32)
    use(0, roi, 2.7*.68, 0.)
    for j in (10, 12, 14):
        use(j, roi, -.90, .30)
    use(16, roi, .8, .22)
    use(24, roi, 1.25, .19)
    use(26, roi, 1.65, .43)
    use(28, roi, -1.65, 0.)
    use(30, roi, -1.5, .33)

    inner = np.zeros((4, 4))
    inner[1, 1], inner[2, 1] = .52, .48
    use(18, inner, -.80, .24)
    use(20, inner[:, ::-1], -.80, .24)
    lower = np.zeros((4, 4))
    lower[2] = [.20, .33, .25, .22]
    use(22, lower, -.85, .27)

    return {
        "conv1.weight": a.astype(np.float32),
        "conv1.bias": b.astype(np.float32),
        "conv2.weight": k.astype(np.float32),
        "conv2.bias": d.astype(np.float32),
        "fc.weight": f.reshape(1, 512).astype(np.float32),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
```