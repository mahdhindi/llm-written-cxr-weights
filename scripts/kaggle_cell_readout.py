# Kaggle notebook cell: condition R (the LLM writes only the readout on 16 fixed filters), journal version step 3.
# Settings: GPU T4, Internet on. Inputs (Add Input):
#   1. the dataset paultimothymooney/chest-xray-pneumonia,
#   2. the competition "RSNA Pneumonia Detection Challenge",
#   3. the output of the earlier GPT-6.2 notebook (Kermany cache, ResNet-50 checkpoint and features),
#   4. the output of the external-validation notebook (its retrained CNN checkpoints, so the rivals match step 2),
#   5. to CONTINUE after a stop: this notebook's earlier version (its finished R runs are kept and skipped).
# Secrets: OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENROUTER_API_KEY. Run with "Save Version -> Save & Run All".

MODELS = [  # tag, provider, API model id, secret, effort  (cheapest first)
    ("kimi31",  "openrouter", "moonshotai/kimi-k3.1-pro", "OPENROUTER_API_KEY", "high"),
    ("gpt62",   "openai",     "gpt-6.2-astra",            "OPENAI_API_KEY",     "high"),
    ("fable52", "anthropic",  "claude-fable-5-2",         "ANTHROPIC_API_KEY",  "high"),
]
STOP_STARTING_AFTER_H = 9.5   # start no new model after this, so scoring finishes before Kaggle's 12-hour limit

import glob, json, os, shutil, subprocess, time
from kaggle_secrets import UserSecretsClient
T0 = time.time()

def sh(cmd, env=None, check=True):
    print(">>", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check, env=env)

if os.path.isdir("/kaggle/working/repo/.git"):
    sh("git -C /kaggle/working/repo pull -q")
else:
    sh("git clone -q https://github.com/mahdhindi/llm-written-cxr-weights /kaggle/working/repo")
os.chdir("/kaggle/working/repo")
sh("pip install -q -r requirements.txt")

def reuse(name, required=True):
    hits = [h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True)]
    if hits:
        os.makedirs(os.path.dirname(name), exist_ok=True); shutil.copy(sorted(hits)[-1], name); print("reused", sorted(hits)[-1])
    elif required:
        raise SystemExit(f"not found in the inputs: {name}")
    return bool(hits)

for name in ["data/cache/images_224.npy", "astra/head/features.npz", "astra/edit/features.npz",
             "runs/resnet50__abl-none__frac-1__seed-42/best.pt"]:
    reuse(name)
for seed in (42, 43):
    for tag in ("", "__practicepool"):
        name = f"runs/writtencnn__abl-none__frac-1__seed-{seed}{tag}/best.pt"
        if not reuse(name, required=False):
            extra = " --train_pool practice" if tag else ""
            sh(f"PYTHONPATH=src python -m cxr.train --model writtencnn --seed {seed} --epochs 12 --img_size 224{extra} --results results/external_retrain")

env0 = dict(os.environ, PYTHONPATH="src")
sh("python -m cxr.readout features", env0)

# Check before any API call: the selection rule's own weights, written as a readout file, must score exactly as the rule.
check = """
import numpy as np, json, subprocess
from cxr.checks import selection_rule
z = np.load("astra/readout/features.npz"); sel = selection_rule(z["val_x"], z["val_y"])
open("/tmp/rule_readout.py", "w").write("import numpy as np\\ndef make_readout():\\n    return np.array(" + repr([float(v) for v in sel["w"]]) + "), 0.0\\n")
subprocess.run(["python", "-m", "cxr.readout", "evaluate", "--readout", "/tmp/rule_readout.py", "--llm", "rule-as-readout", "--tag", "check", "--results", "/tmp/rcheck"], check=True)
rows = json.load(open("/tmp/rcheck/readout_check.json"))["rows"]
assert abs(rows[0]["auroc"] - rows[1]["auroc"]) < 1e-12, rows
print(f"CHECK OK: rule as readout {rows[0]['auroc']:.4f} = selection rule {rows[1]['auroc']:.4f} (paper: 0.893)")
"""
open("/tmp/check_r.py", "w").write(check); sh("python /tmp/check_r.py", env0)

# Continue: copy back finished R runs from an attached earlier version of this notebook.
for prev in glob.glob("/kaggle/input/**/api_runs/*/R_r*", recursive=True):
    dest = "api_runs/" + "/".join(prev.split("/")[-2:])
    if os.path.exists(f"{prev}/run.json") and not os.path.exists(dest):
        shutil.copytree(prev, dest); print("continuing: kept finished run", dest)
for res in glob.glob("/kaggle/input/**/results/readout_*-api_r*", recursive=True):
    if not os.path.exists(f"results/{os.path.basename(res)}"):
        shutil.copy(res, "results/")

secrets = UserSecretsClient()
for tag, provider, model, key, effort in MODELS:
    if (time.time() - T0) / 3600 > STOP_STARTING_AFTER_H:
        print(f"== {STOP_STARTING_AFTER_H} h reached: {tag} not started. Continue in a new version."); continue
    try:
        secret = secrets.get_secret(key)
    except Exception:
        print(f"== no secret {key}: {tag} skipped"); continue
    env = dict(env0, PROVIDER=provider, MODEL=model, TAG=tag, EFFORT=effort, CONDITIONS="R", RUNS="1 2 3", **{key: secret})
    sh("bash scripts/run_api_repeats.sh", env, check=False)

# Gather the R runs in the repo layout, then score every network (R included) on Kermany and RSNA, with bootstraps.
os.makedirs("results/api_readout/api_runs", exist_ok=True)
for d in glob.glob("api_runs/*/R_r*"):
    dest = "results/api_readout/api_runs/" + "/".join(d.split("/")[-2:])
    if os.path.exists(f"{d}/run.json"):
        shutil.rmtree(dest, ignore_errors=True); shutil.copytree(d, dest)
for f in glob.glob("results/readout_*-api_r*"):
    shutil.copy(f, "results/api_readout/")
if not (reuse("data/external/rsna_224.npy", required=False) and reuse("data/external/rsna_index.csv", required=False)):
    rsna = os.path.dirname(glob.glob("/kaggle/input/**/stage_2_detailed_class_info.csv", recursive=True)[0])
    sh(f"python -m cxr.external prepare --rsna {rsna} --workers 4", env0)
sh("python -m cxr.external score", env0)
sh("python -m cxr.external bootstrap", env0)
sh("zip -qr /kaggle/working/readout_runs.zip results/api_readout results/external api_runs -x 'results/external/*.npy'")
print("saved /kaggle/working/readout_runs.zip")
