#!/usr/bin/env bash
# Extra analyses requested in review (Nov 2026). No LLM is called. ~30-40 min on a T4.
# From the repo root, after the data download (cells 0 and 1 of colab_run.ipynb):
#   bash scripts/run_review.sh
# Finished steps are skipped, so re-run after a disconnect.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:${PYTHONPATH:-}"
RAW="${RAW:-data/raw}"

# caches: padded (as published) and stretched (no black bars)
[ -f data/cache/images_224.npy ]         || python -m cxr.prepare_data --source "$RAW" --out data --seed 42 --img_size 224
[ -f data/cache/images_224_stretch.npy ] || python -m cxr.prepare_data --source "$RAW" --out data --seed 42 --img_size 224 --resize stretch

# item 4: simple features alone; existing F networks without padding
[ -f results/checks_shortcuts.md ] || python -m cxr.checks shortcuts
[ -f results/checks_nopad.md ]     || python -m cxr.checks nopad

# item 2: fixed filter bank + selection rule / logistic regression (rivals for F)
[ -f results/checks_filterbank.md ] || python -m cxr.checks filterbank

# item 3: data-matched small CNN (782 practice images only); item 4: trained CNN without padding
for SEED in 42 43; do
  N="writtencnn__abl-none__frac-1__seed-${SEED}__practicepool"
  [ -f "results/${N}.json" ] || python -m cxr.train --model writtencnn --seed "$SEED" --epochs 12 --train_pool practice
  N="writtencnn__abl-none__frac-1__seed-${SEED}__stretch"
  [ -f "results/${N}.json" ] || python -m cxr.train --model writtencnn --seed "$SEED" --epochs 12 --resize stretch
done

# item 3: G linear probe on the 782 practice images only
[ -f astra/head/features.npz ] || python -m cxr.head features
[ -f results/checks_probe782.md ] || python -m cxr.checks probe782

# item 5: paired bootstraps. Needs the SAME fine-tuned ResNet-50 the H edit was written for.
CKPT="runs/resnet50__abl-none__frac-1__seed-42/best.pt"
# The original checkpoint was not saved. Retrain it with the same seed and settings (~5 min), then check whether
# it reproduces the original: the unedited model scored test AUROC 0.966 on all 618 images (0.954 on the scoring half).
[ -f "$CKPT" ] || python -m cxr.train --model resnet50 --seed 42 --epochs 12 --img_size 224 --results results/retrain
[ -f astra/edit/features.npz ] || python -m cxr.edit features | tee results/checks_checkpoint_check.txt
echo ">> original unedited model: test AUROC 0.966 (all 618). If the line above differs, the retrained checkpoint is not identical."
[ -f astra/edit/features.npz ] && { [ -f results/checks_bootstrap.md ] || python -m cxr.checks bootstrap; }

# summary
python - <<'EOF'
import json, pathlib
R = pathlib.Path("results")
for f in ["checks_shortcuts.md", "checks_nopad.md", "checks_filterbank.md", "checks_probe782.md", "checks_bootstrap.md"]:
    p = R / f
    print(p.read_text() if p.exists() else f"(missing {f})")
print("# Trained small CNN, extra runs (official test folder, n = 618)\n")
print("| Run | Test AUROC | Spec. |\n|---|---|---|")
for s in (42, 43):
    for tag in ("practicepool", "stretch"):
        p = R / f"writtencnn__abl-none__frac-1__seed-{s}__{tag}.json"
        if p.exists():
            t = json.loads(p.read_text())["test"]
            print(f"| {tag} seed {s} | {t['auroc']:.3f} | {t['specificity']:.3f} |")
EOF
