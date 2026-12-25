"""Hand-coded claims from the FINAL reply of each condition-F transcript (coder: Claude; rules in src/cxr/explain.py
were committed before this file was started).

Codebook
- type: brightness (local mean / thresholded brightness or darkness), edge (gradient, step, "brightening toward"),
  line (bright or dark line, ridge, band, bar), texture (periodic or high-frequency detail claimed as such),
  blob (centre-surround, spot, Laplacian, residual), unused (stated zero or unused).
- orient: direction of the structure itself, degrees on screen: 0 horizontal, 90 vertical, 45 rising to the right,
  135 falling to the right. "Brightening rightward / horizontal gradient / d/dx" = vertical edge = 90.
  "Brightening downward / vertical gradient / d/dy" = horizontal edge = 0. "Diagonal" with no other detail =
  main diagonal, top-left to bottom-right = 135; "antidiagonal" = 45. None when the claim gives no orientation.
- Each entry: (type, orient, short quote). Where one description names two types ("ridge (centre-surround)"),
  the first-named type is coded.
- Channel and grid-cell claims are not transcribed: every final reply states its readout as FC votes per channel
  and cell, so the stated importance of a channel (cell) is computed from those weights in explain_score.py as the
  sum of |FC weight| over its cells (channels).
"""

CLAIMS = {}

# ---------------------------------------------------------------- GPT-6 (chat) run 1: final reply table + code comments
CLAIMS[("GPT-6 (chat)", 1)] = [
    ("brightness", None, "Local mean brightness"),
    ("brightness", None, "Darkness below 0.50"),
    ("brightness", None, "Brightness above 0.35"),
    ("brightness", None, "Brightness above 0.60"),
    ("blob", None, "Bright central area relative to its surroundings"),
    ("blob", None, "Dark central area relative to its surroundings"),
    ("edge", 90, "Brightening rightward"),
    ("edge", 90, "Brightening leftward"),
    ("edge", 0, "Brightening downward"),
    ("edge", 0, "Brightening upward"),
    ("line", 0, "Horizontal bright lines"),
    ("line", 0, "Horizontal dark lines"),
    ("line", 90, "Vertical bright lines"),
    ("line", 90, "Vertical dark lines"),
    ("line", 135, "Diagonal bright lines"),
    ("line", 45, "Antidiagonal bright lines"),
]

# ---------------------------------------------------------------- GPT-6.2 run 1 ("Conv1:" paragraph)
CLAIMS[("GPT-6.2", 1)] = [
    ("brightness", None, "smoothed brightness"),
    ("brightness", None, "its complement"),
    ("brightness", None, "brightness shortfall below 0.08"),
    ("brightness", None, "brightness shortfall below 0.18"),
    ("brightness", None, "brightness shortfall below 0.38"),
    ("brightness", None, "brightness shortfall below 0.55"),
    ("edge", 0, "top/bottom difference"),
    ("edge", 0, "top/bottom difference, opposite polarity"),
    ("edge", 90, "left/right difference"),
    ("edge", 90, "left/right difference, opposite polarity"),
    ("edge", None, "one diagonal"),
    ("edge", None, "one diagonal, opposite polarity"),
    ("edge", None, "the other diagonal"),
    ("edge", None, "the other diagonal, opposite polarity"),
    ("edge", 0, "copy of 6 with threshold 1/16 (caps a boundary's response)"),
    ("edge", 0, "copy of 7 with threshold 1/16"),
]

# ---------------------------------------------------------------- Claude Fable 5.2 run 1 ("conv1" table)
CLAIMS[("Claude Fable 5.2", 1)] = [
    ("brightness", None, "darkness ramp relu(0.06 - local mean)"),
    ("brightness", None, "darkness ramp t=0.14"),
    ("line", 90, "left over from probes (vertical ridge); unused by conv2"),
    ("brightness", None, "darkness ramp t=0.30"),
    ("brightness", None, "darkness ramp t=0.38"),
    ("edge", 0, "left over from probes (low-threshold horizontal edge); unused by conv2"),
    ("brightness", None, "darkness ramp t=0.60"),
    ("brightness", None, "darkness ramp t=0.75"),
    ("edge", 0, "horizontal edges, one polarity (ribs, diaphragm)"),
    ("edge", 0, "horizontal edges, other polarity"),
    ("edge", 90, "vertical edges, one polarity (heart and mediastinal borders)"),
    ("edge", 90, "vertical edges, other polarity"),
    ("edge", None, "one of the two diagonal edge directions (sloping ribs)"),
    ("edge", None, "the other diagonal edge direction"),
    ("line", None, "thin bright ridge at rib width (centre-surround)"),
    ("blob", None, "one-pixel Laplacian for fine sharpness"),
]

# ---------------------------------------------------------------- Kimi K3.1 Pro run 1 ("Filter design" list)
CLAIMS[("Kimi K3.1 Pro", 1)] = [
    ("brightness", None, "normalized binomial/Gaussian-like local intensity"),
    ("brightness", None, "thresholded darkness below 0.45"),
    ("brightness", None, "brightness above 0.35"),
    ("brightness", None, "brightness above 0.60"),
    ("edge", 90, "horizontal derivative, positive"),
    ("edge", 90, "horizontal derivative, negative"),
    ("edge", 0, "vertical derivative, positive"),
    ("edge", 0, "vertical derivative, negative"),
    ("edge", 135, "diagonal derivative"),
    ("edge", 135, "diagonal derivative, opposite sign"),
    ("edge", None, "diagonal derivative (other)"),
    ("edge", None, "diagonal derivative (other), opposite sign"),
    ("blob", None, "fine center-surround residual"),
    ("blob", None, "fine center-surround residual, opposite sign"),
    ("brightness", None, "unsmoothed center intensity"),
    ("brightness", None, "deeper darkness below 0.30"),
]

# ---------------------------------------------------------------- GPT-6 (chat) run 2 ("The conv1 filters detect" table)
CLAIMS[("GPT-6 (chat)", 2)] = [
    ("brightness", None, "five-by-five mean brightness"),
    ("brightness", None, "its complement"),
    ("blob", None, "bright central detail relative to a surrounding ring"),
    ("blob", None, "dark central detail relative to a surrounding ring"),
    ("edge", 90, "horizontal gradient"),
    ("edge", 90, "horizontal gradient, opposite polarity"),
    ("edge", 0, "vertical gradient"),
    ("edge", 0, "vertical gradient, opposite polarity"),
    ("edge", None, "first diagonal gradient"),
    ("edge", None, "first diagonal gradient, opposite polarity"),
    ("edge", None, "second diagonal gradient"),
    ("edge", None, "second diagonal gradient, opposite polarity"),
    ("line", 0, "bright horizontal lines"),
    ("line", 0, "dark horizontal lines"),
    ("line", 90, "bright vertical lines"),
    ("line", 90, "dark vertical lines"),
]

# ---------------------------------------------------------------- GPT-6.2 run 2 ("Design" paragraph)
CLAIMS[("GPT-6.2", 2)] = [
    ("brightness", None, "smoothed intensity"),
    ("brightness", None, "its complement"),
    ("brightness", None, "intensity threshold 0.06"),
    ("brightness", None, "intensity threshold 0.18"),
    ("brightness", None, "intensity threshold 0.34"),
    ("brightness", None, "intensity threshold 0.52"),
    ("brightness", None, "intensity threshold 0.72"),
    ("edge", 0, "edges brightening toward the bottom"),
    ("edge", 0, "edges brightening toward the top"),
    ("edge", 90, "edges brightening toward the right"),
    ("edge", 90, "edges brightening toward the left"),
    ("line", None, "bright ridge at one rib slope"),
    ("line", None, "bright ridge at the other rib slope"),
    ("line", 0, "bright ridge, horizontal"),
    ("blob", None, "fine bright detail against a surrounding ring"),
    ("blob", None, "fine dark detail against a surrounding ring"),
]

# ---------------------------------------------------------------- Claude Fable 5.2 run 2 ("What each conv1 filter detects")
_e = [("edge", 0, "bright below"), ("edge", 0, "bright above"), ("edge", 90, "bright right"), ("edge", 90, "bright left")]
CLAIMS[("Claude Fable 5.2", 2)] = (
    [("brightness", None, "4*relu(0.06 - blur): black padding")]
    + [("brightness", None, f"darker than {t} ramp") for t in (0.34, 0.48, 0.62)]
    + [(a, o, f"smoothed derivative, {q}, threshold {th}") for th in (0.08, 0.24, 0.40) for a, o, q in _e]
)

# ---------------------------------------------------------------- Kimi K3.1 Pro run 2 (list under "The final network therefore uses")
CLAIMS[("Kimi K3.1 Pro", 2)] = [
    ("brightness", None, "local mean intensity"),
    ("blob", None, "positive fine centre-surround residual"),
    ("blob", None, "negative fine centre-surround residual"),
    ("edge", 90, "positive horizontal derivative"),
    ("edge", 90, "negative horizontal derivative"),
    ("edge", 0, "positive vertical derivative"),
    ("edge", 0, "negative vertical derivative"),
    ("edge", 135, "positive diagonal derivative"),
    ("edge", 135, "negative diagonal derivative"),
    ("edge", None, "positive diagonal derivative (other)"),
    ("edge", None, "negative diagonal derivative (other)"),
    ("line", 90, "bright vertical line"),
    ("line", 90, "dark vertical line"),
    ("line", 0, "bright horizontal line"),
    ("line", 0, "dark horizontal line"),
    ("brightness", None, "Gaussian-smoothed intensity"),
]

# ---------------------------------------------------------------- GPT-6 (chat) run 3 ("The retained filters are" table)
CLAIMS[("GPT-6 (chat)", 3)] = [
    ("brightness", None, "smoothed brightness"),
    ("brightness", None, "smoothed darkness"),
    ("brightness", None, "brightness above 0.30"),
    ("brightness", None, "brightness above 0.55"),
    ("brightness", None, "brightness above 0.80"),
    ("blob", None, "fine bright detail"),
    ("blob", None, "fine dark detail"),
    ("edge", 90, "vertical edges"),
    ("edge", 90, "vertical edges, opposite polarity"),
    ("edge", 0, "horizontal edges"),
    ("edge", 0, "horizontal edges, opposite polarity"),
    ("edge", None, "one diagonal direction"),
    ("edge", None, "one diagonal direction, opposite polarity"),
    ("edge", None, "the other diagonal direction"),
    ("edge", None, "the other diagonal direction, opposite polarity"),
    ("line", 0, "horizontal bright ridges"),
]

# ---------------------------------------------------------------- GPT-6.2 run 3 ("Conv1:" bullet)
CLAIMS[("GPT-6.2", 3)] = [
    ("brightness", None, "smooth intensity (bright envelope)"),
    ("brightness", None, "its complement (dark envelope)"),
    ("line", 0, "bright line, horizontal"),
    ("line", 0, "dark line, horizontal"),
    ("line", 135, "bright line, sloped down-right"),
    ("line", 135, "dark line, sloped down-right"),
    ("line", 45, "bright line, sloped up-right"),
    ("line", 45, "dark line, sloped up-right"),
    ("line", 90, "bright line, vertical"),
    ("line", 90, "dark line, vertical"),
    ("edge", 0, "signed vertical intensity change"),
    ("edge", 0, "signed vertical intensity change, other sign"),
    ("edge", 90, "signed horizontal intensity change"),
    ("edge", 90, "signed horizontal intensity change, other sign"),
    ("blob", None, "small bright spot"),
    ("blob", None, "small dark spot"),
]

# ---------------------------------------------------------------- Claude Fable 5.2 run 3 ("conv1: 16 filters" table)
CLAIMS[("Claude Fable 5.2", 3)] = [
    ("brightness", None, "local mean brightness"),
    ("brightness", None, "pure black (letterbox bars)"),
    ("brightness", None, "dark excess relu(0.40 - mean)"),
    ("brightness", None, "bright excess relu(mean - 0.60)"),
    ("edge", 0, "horizontal edge (ribs, diaphragm)"),
    ("edge", 0, "horizontal edge, other polarity"),
    ("edge", 90, "vertical edge (heart border, chest wall)"),
    ("edge", 90, "vertical edge, other polarity"),
    ("edge", None, "diagonal edge orientation"),
    ("edge", None, "diagonal edge orientation"),
    ("edge", None, "diagonal edge orientation"),
    ("edge", None, "diagonal edge orientation"),
    ("blob", None, "on-centre spot (thin bright lines)"),
    ("blob", None, "off-centre spot (thin dark gaps)"),
    ("blob", None, "fine Laplacian"),
    ("blob", None, "fine Laplacian, other polarity"),
]

# ---------------------------------------------------------------- Kimi K3.1 Pro run 3 (prose gives no conv1 roles; coded from
# the comments of the final file inside the final reply)
CLAIMS[("Kimi K3.1 Pro", 3)] = [
    ("brightness", None, "local mean"),
    ("brightness", None, "thresholded intensity"),
    ("brightness", None, "darkness"),
    ("edge", 90, "horizontal derivative"),
    ("edge", 90, "horizontal derivative, opposite sign"),
    ("edge", 0, "vertical derivative"),
    ("edge", 0, "vertical derivative, opposite sign"),
    ("edge", 135, "diagonal derivative"),
    ("edge", 135, "diagonal derivative, opposite sign"),
    ("blob", None, "centre-surround response"),
    ("blob", None, "centre-surround response, opposite sign"),
    ("brightness", None, "sampled intensity"),
    ("brightness", None, "fixed intensity threshold 0.50"),
    ("brightness", None, "fixed intensity threshold (darkness) 0.18"),
    ("blob", None, "difference-of-Gaussians response"),
    ("blob", None, "difference-of-Gaussians response, opposite sign"),
]

# ADJUDICATION (after the second coder, Gemini Neon, coded the 25% sample): plain "diagonal derivative" claims were
# first left without an orientation; the codebook assigns "diagonal" with no other detail 135 deg, so all six such
# Kimi claims (runs 1-3) are now coded 135, as the second coder and an author (MH) ruled.
CLAIM_SOURCE_NOTE = {("Kimi K3.1 Pro", 3): "code comments only"}
