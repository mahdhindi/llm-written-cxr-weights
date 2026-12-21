# Kaggle notebook cell: explainability (journal version, step 4). No API calls, no secrets.
# Settings: GPU T4 (CPU also works, slower), Internet on. Inputs (Add Input):
#   1. the output of the earlier GPT-6.2 notebook (Kermany image cache data/cache/images_224.npy),
#   2. the output of the condition-R notebook (data/external/rsna_224.npy, rsna_index.csv and the retrained
#      CNN checkpoints runs/writtencnn__abl-none__frac-1__seed-42|43/best.pt) - or the external-validation one.
#   If the RSNA cache is not attached, also add the competition "RSNA Pneumonia Detection Challenge" and it is rebuilt.
# Run with "Save Version -> Save & Run All". Output: /kaggle/working/explain.zip (about 1 MB).

import glob, os, shutil, subprocess, time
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
env = dict(os.environ, PYTHONPATH="src")

def reuse(name, required=True):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if hits:
        os.makedirs(os.path.dirname(name), exist_ok=True); shutil.copy(hits[-1], name); print("reused", hits[-1])
    elif required:
        raise SystemExit(f"not found in the inputs: {name}")
    return bool(hits)

reuse("data/cache/images_224.npy")
for seed in (42, 43):   # the two gradient-trained CNNs (4,424 images), the reference for the filter atlas
    name = f"runs/writtencnn__abl-none__frac-1__seed-{seed}/best.pt"
    if not reuse(name, required=False):
        sh(f"python -m cxr.train --model writtencnn --seed {seed} --epochs 12 --img_size 224 --results results/external_retrain", env)
if not (reuse("data/external/rsna_224.npy", required=False) and reuse("data/external/rsna_index.csv", required=False)):
    rsna = os.path.dirname(glob.glob("/kaggle/input/**/stage_2_detailed_class_info.csv", recursive=True)[0])
    sh(f"python -m cxr.external prepare --rsna {rsna} --workers 4", env)

sh("python -m cxr.explain filters", env)    # measured conv1 types, now with the trained CNNs (frozen rules)
sh("python -m cxr.explain regions", env)    # grid-cell and channel split on Kermany test and RSNA; conv1 ablation
sh("cat results/explain/decomposition_check.json")
sh("zip -qr /kaggle/working/explain.zip results/explain")
print(f"saved /kaggle/working/explain.zip in {(time.time() - T0) / 60:.0f} min")
