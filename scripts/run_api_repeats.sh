#!/usr/bin/env bash
# Repeat runs through the API (review item 1): conditions A, B, C, D, E, G, H, three runs each. F is kept as is.
# Needs OPENAI_API_KEY and ASTRA_MODEL in the environment, and the data cache (cells 0 and 1 of colab_run.ipynb).
# E/H need the fine-tuned ResNet-50 checkpoint runs/resnet50__abl-none__frac-1__seed-42/best.pt.
# Finished runs (api_runs/<C>_r<n>/run.json) are skipped, so re-run after a disconnect.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:${PYTHONPATH:-}"
RAW="${RAW:-data/raw}"
[ -f data/cache/images_224.npy ] || python -m cxr.prepare_data --source "$RAW" --out data --seed 42 --img_size 224
CKPT="runs/resnet50__abl-none__frac-1__seed-42/best.pt"
case " ${CONDITIONS:-A C B D G E H} " in *" E "*|*" H "*)
  [ -f "$CKPT" ] || python -m cxr.train --model resnet50 --seed 42 --epochs 12 --img_size 224 --results results/retrain ;; esac
CONDITIONS="${CONDITIONS:-A C B D G E H}"
RUNS="${RUNS:-1 2 3}"
for C in $CONDITIONS; do
  for R in $RUNS; do
    if [ -f "api_runs/${C}_r${R}/run.json" ]; then
      if grep -q '"scoring_ok": true' "api_runs/${C}_r${R}/run.json"; then echo "skip ${C} run ${R} (done)"; continue; fi
      [ -f "api_runs/${C}_r${R}/final.py" ] && { python -m cxr.llm_runner --condition "$C" --run "$R" --rescore; continue; }
    fi
    rm -rf "api_runs/${C}_r${R}"
    python -m cxr.llm_runner --condition "$C" --run "$R" || echo "!! ${C} run ${R} failed; re-run the script to retry it"
  done
done
python - <<'PY'
import json, pathlib
rows = []
for f in sorted(pathlib.Path("api_runs").glob("*/run.json")):
    d = json.loads(f.read_text())
    rows.append(f"| {d['condition']} | {d['run']} | {', '.join(d['model_reported'])} | {d['practice_passes']} | "
                f"{d['tokens']['input']:,} / {d['tokens']['output']:,} | {d['wall_seconds'] / 60:.1f} | {'yes' if d['finished'] else 'NO'} |")
print("| Condition | Run | Model (API) | Passes | Tokens in / out | Minutes | Finished |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows))
PY
