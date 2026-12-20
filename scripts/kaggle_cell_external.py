# Kaggle notebook cell: external validation on RSNA (journal version, step 2). No API calls, no API keys.
# Settings: GPU T4, Internet on. Inputs (Add Input):
#   1. the competition "RSNA Pneumonia Detection Challenge" (accept its rules on Kaggle first),
#   2. the dataset paultimothymooney/chest-xray-pneumonia,
#   3. the output of the earlier GPT-6.2 notebook (Kermany cache, ResNet-50 checkpoint and features, trained CNNs).
# Run with "Save Version -> Save & Run All". About 1 hour.

import glob, os, shutil, subprocess

def sh(cmd, env=None):
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, env=env)

if os.path.isdir("/kaggle/working/repo/.git"):
    sh("git -C /kaggle/working/repo pull -q")
else:
    sh("git clone -q https://github.com/mahdhindi/llm-written-cxr-weights /kaggle/working/repo")
os.chdir("/kaggle/working/repo")
sh("pip install -q -r requirements.txt")

# Reuse the paper's Kermany cache, ResNet-50 checkpoint, features and trained CNNs from the earlier notebook output.
for name in ["data/cache/images_224.npy", "astra/head/features.npz", "astra/edit/features.npz",
             "runs/resnet50__abl-none__frac-1__seed-42/best.pt"]:
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"not found in the inputs: {name}. Attach the earlier GPT-6.2 notebook output.")
    os.makedirs(os.path.dirname(name), exist_ok=True); shutil.copy(hits[0], name); print("reused", hits[0])
for seed in (42, 43):
    for tag in ("", "__practicepool"):
        name = f"runs/writtencnn__abl-none__frac-1__seed-{seed}{tag}/best.pt"
        hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
        if hits:
            os.makedirs(os.path.dirname(name), exist_ok=True); shutil.copy(hits[0], name); print("reused", hits[0])
        else:   # retrain with the paper's settings (about 4 minutes each on a T4; not bit-identical to the paper's run)
            extra = " --train_pool practice" if tag else ""
            print(f"retraining {name}")
            sh(f"PYTHONPATH=src python -m cxr.train --model writtencnn --seed {seed} --epochs 12 --img_size 224{extra} --results results/external_retrain")

rsna = os.path.dirname(glob.glob("/kaggle/input/**/stage_2_detailed_class_info.csv", recursive=True)[0])
env = dict(os.environ, PYTHONPATH="src")
sh(f"python -m cxr.external prepare --rsna {rsna} --workers 4", env)
sh("python -m cxr.external score", env)
sh("python -m cxr.external bootstrap", env)

sh("zip -qr /kaggle/working/external_rsna.zip results/external results/external_retrain data/external/rsna_index.csv "
   "-x 'results/external/*.npy'")
print("saved /kaggle/working/external_rsna.zip")
