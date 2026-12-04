import os, shutil, tarfile, subprocess
from huggingface_hub import HfApi, hf_hub_download

REPO, NVME, SAVE = "CircuitNet/CircuitNet", "/opt/dlami/nvme", "/opt/dlami/nvme/circuitnet_data"
DL, EXT, CACHE = f"{NVME}/raw_dl", f"{NVME}/raw_ext", f"{NVME}/hf_cache"

archives = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                  if f.startswith("CircuitNet-N14/routability_features/") and f.endswith(".tar.gz"))
print(f"Found {len(archives)} archives:", archives, flush=True)

for i, rel in enumerate(archives, 1):
    print(f"\n[{i}/{len(archives)}] Streaming {rel} ...", flush=True)
    for d in (DL, EXT):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)
    tar_p = hf_hub_download(REPO, filename=rel, repo_type="dataset", local_dir=DL, cache_dir=CACHE)
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(EXT)
    shutil.rmtree(DL, ignore_errors=True); shutil.rmtree(CACHE, ignore_errors=True)
    feat_root = next(dp for dp, dn, _ in os.walk(EXT) if "macro_region" in dn)
    link = os.path.join(feat_root, "routability_features_decompressed")
    if not os.path.exists(link):
        os.symlink(feat_root, link)
    subprocess.run(["python", "preprocess_scripts/generate_training_set.py",
                    "--task", "congestion", "--data_path", feat_root, "--save_path", SAVE], check=True)
    shutil.rmtree(EXT, ignore_errors=True)

print("All 8 N14 archives packed!", flush=True)
