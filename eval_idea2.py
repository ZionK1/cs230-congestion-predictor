import os, glob, json, collections, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets.congestion_dataset import CongestionDataset
from models.gpdl import GPDL
from models.res_cbam_gpdl import ResCBAM_GPDL

FAMILY_MAP = {
    "RISCY": "CPU (RISC-V)", "RISCY-FPU": "CPU (RISC-V)",
    "zero-riscy": "CPU (RISC-V)", "openc910-1": "CPU (RISC-V)",
    "Vortex-small": "GPU (Vortex)", "Vortex-large": "GPU (Vortex)",
    "nvdla-small": "AI Accel (NVDLA)", "nvdla-large": "AI Accel (NVDLA)",
}

def load_m(model, root, dev):
    p = sorted(glob.glob(f"{root}/**/*50000*.pth", recursive=True) or glob.glob(f"{root}/*.pth"))[-1]
    sd = torch.load(p, map_location=dev)
    sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    return model.eval()

def batch_ssim(p, t):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, my = F.avg_pool2d(p, 11, 1, 5), F.avg_pool2d(t, 11, 1, 5)
    sx = F.avg_pool2d(p * p, 11, 1, 5) - mx * mx
    sy = F.avg_pool2d(t * t, 11, 1, 5) - my * my
    sxy = F.avg_pool2d(p * t, 11, 1, 5) - mx * my
    smap = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx + sy + C2) + 1e-6)
    return smap.view(p.size(0), -1).mean(dim=1)

@torch.no_grad()
def main():
    out_dir = "work_dir/idea2_outputs"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open("n14_full_args.json"))
    loader = DataLoader(CongestionDataset(cfg["ann_file_test"], cfg["dataroot"], test_mode=True),
                        batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    gpdl = load_m(GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/n14_gpdl", dev)
    cust = load_m(ResCBAM_GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/n14_rescbam_gpdl", dev)

    rows, worst_cases = [], []
    for feat, target, paths in loader:
        feat, target = feat.to(dev), target.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pg, pc = gpdl(feat).float().clamp(0, 1), cust(feat).float().clamp(0, 1)
        B = feat.size(0)
        ft, fg, fc = target.view(B, -1), pg.view(B, -1), pc.view(B, -1)
        den = (ft.max(1).values - ft.min(1).values).clamp(min=1e-6)
        ng, nc = torch.sqrt(((fg - ft) ** 2).mean(1)) / den, torch.sqrt(((fc - ft) ** 2).mean(1)) / den
        sg, sc = batch_ssim(pg, target), batch_ssim(pc, target)
        pos = (ft >= torch.quantile(ft, 0.95, dim=1, keepdim=True)) & (ft > 1e-4)
        cnt = pos.sum(1).clamp(min=1).float()
        tg = (((fg >= torch.quantile(fg, 0.95, dim=1, keepdim=True)) & pos).sum(1).float() / cnt)
        tc = (((fc >= torch.quantile(fc, 0.95, dim=1, keepdim=True)) & pos).sum(1).float() / cnt)
        macro_cov = (feat[:, 0].view(B, -1) > 0.5).float().mean(1)

        for i in range(B):
            base = os.path.basename(str(paths[i]))
            des = base.split("_freq_")[0] if "_freq_" in base else base.split("_")[0]
            fam = FAMILY_MAP.get(des, "Other")
            rec = dict(des=des, fam=fam, macro=float(macro_cov[i].cpu()),
                       ng=float(ng[i].cpu()), nc=float(nc[i].cpu()),
                       sg=float(sg[i].cpu()), sc=float(sc[i].cpu()),
                       tg=float(tg[i].cpu()), tc=float(tc[i].cpu()))
            rows.append(rec)
            worst_cases.append((rec["nc"], des, base, feat[i].cpu().numpy(),
                                target[i, 0].cpu().numpy(), pg[i, 0].cpu().numpy(), pc[i, 0].cpu().numpy()))

    def summarize(title, key_fn):
        groups = collections.defaultdict(list)
        for r in rows: groups[key_fn(r)].append(r)
        lines = [f"\n=== {title} ===",
                 f"{'Group':<20} | {'N':>5} | {'Macro%':>6} | {'GPDL NRMS':>9} | {'Ours NRMS':>9} | {'dNRMS':>7} | {'GPDL SSIM':>9} | {'Ours SSIM':>9} | {'Ours Top5%':>10}",
                 "-" * 106]
        for k in sorted(groups.keys()):
            g = groups[k]
            m_ng, m_nc = np.mean([x["ng"] for x in g]), np.mean([x["nc"] for x in g])
            lines.append(f"{k:<20} | {len(g):>5} | {np.mean([x['macro']*100 for x in g]):>5.1f}% | "
                         f"{m_ng:>9.4f} | {m_nc:>9.4f} | {(m_nc-m_ng)/m_ng*100:>+6.1f}% | "
                         f"{np.mean([x['sg'] for x in g]):>9.4f} | {np.mean([x['sc'] for x in g]):>9.4f} | "
                         f"{np.mean([x['tc']*100 for x in g]):>9.1f}%")
        return "\n".join(lines), groups

    t1, g_des = summarize("IDEA 2A: PER-DESIGN BREAKDOWN", lambda r: r["des"])
    t2, _ = summarize("IDEA 2B: HARDWARE FAMILY BREAKDOWN", lambda r: r["fam"])
    t3, _ = summarize("IDEA 2C: MACRO BLOCKAGE DENSITY BUCKETS",
                      lambda r: "1. Low (<20%)" if r["macro"] < 0.2 else ("2. Med (20-40%)" if r["macro"] < 0.4 else "3. High (>=40%)"))
    full_txt = f"{t1}\n{t2}\n{t3}\n"
    print(full_txt, flush=True); open(f"{out_dir}/idea2_breakdown.txt", "w").write(full_txt)

    # Bar chart by design + scatter vs macro blockage
    designs = sorted(g_des.keys())
    x = np.arange(len(designs))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].bar(x - 0.18, [np.mean([r["ng"] for r in g_des[d]]) for d in designs], 0.35, label="GPDL", color="#d62728", alpha=0.85)
    ax[0].bar(x + 0.18, [np.mean([r["nc"] for r in g_des[d]]) for d in designs], 0.35, label="ResCBAM-GPDL", color="#1f77b4", alpha=0.9)
    ax[0].set_xticks(x); ax[0].set_xticklabels(designs, rotation=20, ha="right")
    ax[0].set_ylabel("Avg. NRMS (Lower is Better)"); ax[0].set_title("(a) Test NRMS by Unseen Chip Design"); ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)

    for fam, col in [("CPU (RISC-V)", "#2ca02c"), ("GPU (Vortex)", "#ff7f0e"), ("AI Accel (NVDLA)", "#9467bd")]:
        sub = [r for r in rows if r["fam"] == fam]
        if sub:
            ax[1].scatter([r["macro"]*100 for r in sub], [(r["ng"]-r["nc"])/r["ng"]*100 for r in sub],
                          s=10, alpha=0.35, label=fam, color=col)
    ax[1].axhline(0, color="black", ls="--", lw=1)
    ax[1].set_xlabel("Macro Blockage Area (%)"); ax[1].set_ylabel("Relative NRMS Reduction vs. GPDL (%)")
    ax[1].set_title("(b) Our Advantage vs. Floorplan Macro Density"); ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(f"{out_dir}/idea2_design_breakdown.pdf", dpi=300); fig.savefig(f"{out_dir}/idea2_design_breakdown.png", dpi=300); plt.close(fig)

    # Worst-case failure modes gallery (pick worst chip from up to 3 distinct designs)
    worst_cases.sort(key=lambda x: x[0], reverse=True)
    picked, seen = [], set()
    for w in worst_cases:
        if w[1] not in seen:
            picked.append(w); seen.add(w[1])
        if len(picked) == 3: break
    fig, axes = plt.subplots(len(picked), 5, figsize=(13, 2.6 * len(picked)))
    if len(picked) == 1: axes = np.expand_dims(axes, 0)
    cols = ["Macros + Pin RUDY", "Ground Truth", "GPDL", "ResCBAM-GPDL", "Residual |Ours - GT|"]
    for r, (err, des, fname, f_arr, gt, g_arr, c_arr) in enumerate(picked):
        vm = max(float(np.percentile(gt, 99.5)), 0.35)
        for c, (im_a, cm, v1) in enumerate([(np.clip(0.55*f_arr[2]+0.45*f_arr[0], 0, 1), "magma", 1.0),
                                            (gt, "inferno", vm), (g_arr, "inferno", vm), (c_arr, "inferno", vm),
                                            (np.abs(c_arr - gt), "OrRd", 0.35)]):
            im = axes[r, c].imshow(im_a, cmap=cm, vmin=0, vmax=v1)
            if r == 0: axes[r, c].set_title(cols[c], fontsize=9.5, fontweight="bold")
            if c == 0: axes[r, c].set_ylabel(f"{des}\n(NRMS={err:.3f})", fontsize=9, fontweight="bold")
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            plt.colorbar(im, ax=axes[r, c], fraction=0.046, pad=0.03)
    plt.tight_layout(); fig.savefig(f"{out_dir}/idea2_failure_cases.pdf", dpi=300); fig.savefig(f"{out_dir}/idea2_failure_cases.png", dpi=300); plt.close(fig)
    print(f"Saved Idea 2 tables and figures in {out_dir}/", flush=True)

if __name__ == "__main__":
    main()
