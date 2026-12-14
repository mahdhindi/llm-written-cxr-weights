#!/usr/bin/env bash
# Repeat runs through an LLM API: every condition (A-H), three runs each.
#   GPT-6.2 (paper):   OPENAI_API_KEY + ASTRA_MODEL=gpt-6.2-astra                     -> api_runs/<C>_r<n>/
#   Other models:      PROVIDER=anthropic|google|openrouter MODEL=<api id> TAG=<short> -> api_runs/<TAG>/<C>_r<n>/
#                      + ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY
# Needs the data cache (built below on first use).
# E/H need the fine-tuned ResNet-50 checkpoint runs/resnet50__abl-none__frac-1__seed-42/best.pt.
# Finished runs (api_runs/<C>_r<n>/run.json) are skipped, so re-run after a disconnect.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:${PYTHONPATH:-}"
RAW="${RAW:-data/raw}"
[ -f data/cache/images_224.npy ] || python -m cxr.prepare_data --source "$RAW" --out data --seed 42 --img_size 224
CKPT="runs/resnet50__abl-none__frac-1__seed-42/best.pt"
case " ${CONDITIONS:-A C B D F G E H} " in *" E "*|*" H "*)
  [ -f "$CKPT" ] || python -m cxr.train --model resnet50 --seed 42 --epochs 12 --img_size 224 --results results/retrain ;; esac
CONDITIONS="${CONDITIONS:-A C B D F G E H}"
RUNS="${RUNS:-1 2 3}"
PROVIDER="${PROVIDER:-openai}"; MODEL="${MODEL:-${ASTRA_MODEL:-}}"; TAG="${TAG:-}"
OUT="api_runs${TAG:+/$TAG}"
ARGS=(--provider "$PROVIDER" --model "$MODEL"); [ -n "$TAG" ] && ARGS+=(--tag "$TAG"); [ -n "${EFFORT:-}" ] && ARGS+=(--effort "$EFFORT")
STOP_AFTER_H="${STOP_AFTER_H:-0}"   # >0: start no new run after this many hours (Kaggle stops a version at 12 h)
for C in $CONDITIONS; do
  for R in $RUNS; do
    D="${OUT}/${C}_r${R}"
    if [ "$STOP_AFTER_H" != "0" ] && [ "$SECONDS" -gt "$(( STOP_AFTER_H * 3600 ))" ]; then
      echo "== ${STOP_AFTER_H} h reached: not starting ${C} run ${R}. Continue in a new version (see kaggle_cell_models.py)."
      break 2
    fi
    if [ -f "$D/run.json" ]; then
      if grep -q '"scoring_ok": true' "$D/run.json"; then echo "skip ${TAG:-gpt} ${C} run ${R} (done)"; continue; fi
      [ -f "$D/final.py" ] && { python -m cxr.llm_runner "${ARGS[@]}" --condition "$C" --run "$R" --rescore; continue; }
    fi
    rm -rf "$D"
    python -m cxr.llm_runner "${ARGS[@]}" --condition "$C" --run "$R" || echo "!! ${TAG:-gpt} ${C} run ${R} failed; re-run the script to retry it"
  done
done
OUT="$OUT" python - <<'PY'
import json, os, pathlib
rows = []
for f in sorted(pathlib.Path(os.environ["OUT"]).glob("*/run.json")):
    d = json.loads(f.read_text())
    rows.append(f"| {d['condition']} | {d['run']} | {', '.join(d['model_reported'])} | {d['practice_passes']} | "
                f"{d['tokens']['input']:,} / {d['tokens']['output']:,} | {d['wall_seconds'] / 60:.1f} | {'yes' if d['finished'] else 'NO'} |")
print("| Condition | Run | Model (API) | Passes | Tokens in / out | Minutes | Finished |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows))
PY
