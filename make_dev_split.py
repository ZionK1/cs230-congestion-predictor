import os, random, collections

random.seed(42)
lines = [l.strip() for l in open("./files/train_N14_clean.csv") if l.strip()]
by_des = collections.defaultdict(lambda: collections.defaultdict(list))

for l in lines:
    base = os.path.basename(l.split(",")[0])
    des = base.split("_freq_")[0]
    # Group synthesis/frequency sweeps sharing the same macro floorplan together
    parts = base.split("_")
    fp_key = "_".join(parts[:6]) if len(parts) >= 6 else base
    by_des[des][fp_key].append(l)

train_out, dev_out = [], []
for des, groups in sorted(by_des.items()):
    keys = sorted(groups.keys())
    random.shuffle(keys)
    if len(keys) >= 10:
        n_dev = max(1, int(round(0.10 * len(keys))))
        for k in keys[:n_dev]: dev_out.extend(groups[k])
        for k in keys[n_dev:]: train_out.extend(groups[k])
    else:
        all_rows = [r for k in keys for r in groups[k]]
        random.shuffle(all_rows)
        n_dev = max(1, int(round(0.10 * len(all_rows))))
        dev_out.extend(all_rows[:n_dev]); train_out.extend(all_rows[n_dev:])

open("./files/train_N14_90.csv", "w").write("\n".join(train_out) + "\n")
open("./files/dev_N14_10.csv", "w").write("\n".join(dev_out) + "\n")
print(f"Created split -> Train90: {len(train_out)} | Dev10: {len(dev_out)}")
