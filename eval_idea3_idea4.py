import os, json, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets.congestion_dataset import CongestionDataset
from models.gpdl import GPDL
from models.res_cbam_gpdl import ResCBAM_GPDL

DESIGNS = ["zero-riscy", "openc910-1", "Vortex-large"]

def batch_ssim(p, t):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, my = F.avg_pool2d(p, 11, 1, 5), F.avg_pool2d(t, 11, 1, 5)
    sx, sy = F.avg_pool2d(p*p, 11, 1, 5) - mx*mx, F.avg_pool2d(t*t, 11, 1, 5) - my*my
    sxy = F.avg_pool2d(p*t, 11, 1, 5) - mx*my
    return (((2*mx*my + C1)*(2*sxy + C2))/((mx*mx + my*my + C1)*(sx + sy + C2) + 1e-6)).view(p.size(0), -1).mean(1)

@torch.no_grad()
def eval_one(name, model, ckpt, loader, dev):
    sd = torch.load(ckpt, map_location=dev)
    sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    model.eval()
    nbins = 2000
    pos_h, neg_h = torch.zeros(nbins, dtype=torch.float64, device=dev), torch.zeros(nbins, dtype=torch.float64, device=dev)
    nrms_all, ssim_all, peak_all, top5_all = [], [], [], []
    by_d = {d: [] for d in DESIGNS}

    for feat, target, paths in loader:
        feat, target = feat.to(dev), target.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(feat).float().clamp(0, 1)
        B = feat.size(0)
        ft, fp = target.view(B, -1), pred.view(B, -1)
        den = (ft.max(1).values - ft.min(1).values).clamp(min=1e-6)
        nrms = (torch.sqrt(((fp - ft)**2).mean(1)) / den).cpu().numpy()
        ssim = batch_ssim(pred, target).cpu().numpy()
        pos = (ft >= torch.quantile(ft, 0.95, dim=1, keepdim=True)) & (ft > 1e-4)
        cnt = pos.sum(1).clamp(min=1).float()
        peak = torch.sqrt((((fp - ft)**2) * pos.float()).sum(1) / cnt).cpu().numpy()
        top5 = (((fp >= torch.quantile(fp, 0.95, dim=1, keepdim=True)) & pos).sum(1).float() / cnt).cpu().numpy()

        nrms_all.extend(nrms); ssim_all.extend(ssim); peak_all.extend(peak); top5_all.extend(top5)
        for i, pth in enumerate(paths):
            b = os.path.basename(str(pth))
            for d in DESIGNS:
                if d in b: by_d[d].append(float(nrms[i]))
        pm = pos.reshape(-1)
        pos_h += torch.histc(fp.reshape(-1)[pm], bins=nbins, min=0.0, max=1.0).double()
        neg_h += torch.histc(fp.reshape(-1)[~pm], bins=nbins, min=0.0, max=1.0).double()

    tp = torch.flip(torch.cumsum(torch.flip(pos_h, [0]), 0), [0]).cpu().numpy()
    fp_c = torch.flip(torch.cumsum(torch.flip(neg_h, [0]), 0), [0]).cpu().numpy()
    rec = tp / max(pos_h.sum().item(), 1.0)
    prec = tp / np.maximum(tp + fp_c, 1.0)
    f1 = float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())
    pr_auc = float(np.sum(np.diff(rec[::-1]) * (prec[::-1][:-1] + prec[::-1][1:]) * 0.5))
    return dict(name=name, nrms=float(np.mean(nrms_all)), ssim=float(np.mean(ssim_all)),
                peak=float(np.mean(peak_all)), top5=float(np.mean(top5_all)*100),
                f1=f1, pr_auc=pr_auc, des={d: float(np.mean(by_d[d])) for d in DESIGNS})

def main():
    out = "work_dir/idea3_4_outputs"; os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda")
    cfg = json.load(open("n14_full_args.json"))
    loader = DataLoader(CongestionDataset(cfg["ann_file_test"], cfg["dataroot"], test_mode=True),
                        batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    runs = [
        ("1. GPDL + MSE (Base)", GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/n14_gpdl/model_iters_50000.pth"),
        ("2. GPDL + CompLoss", GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/ablation_gpdl_comploss/model_iters_50000.pth"),
        ("3. ResCBAM + MSE", ResCBAM_GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/ablation_rescbam_mse/model_iters_50000.pth"),
        ("4. ResCBAM + CompLoss (v1)", ResCBAM_GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/n14_rescbam_gpdl/model_iters_50000.pth"),
        ("5. ResCBAM v2 (BestDev)", ResCBAM_GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/idea4_rescbam_v2/best_dev_model.pth"),
        ("6. ResCBAM v2 (50k)", ResCBAM_GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/idea4_rescbam_v2/model_iters_50000.pth"),
    ]
    res = [eval_one(n, m, c, loader, dev) for n, m, c in runs if os.path.exists(c)]
    hdr = f"{'Model Variant':<28} | {'NRMS':>6} | {'SSIM':>6} | {'PeakRMSE':>8} | {'Top5%':>6} | {'HotF1':>6} | {'PRAUC':>6} | {'zero-r':>6} | {'c910':>6} | {'Vortex':>6}"
    lines = ["=== IDEA 3 & 4 MASTER COMPARISON (N=3544) ===", hdr, "-"*len(hdr)]
    for r in res:
        lines.append(f"{r['name']:<28} | {r['nrms']:>6.4f} | {r['ssim']:>6.4f} | {r['peak']:>8.4f} | {r['top5']:>5.1f}% | {r['f1']:>6.4f} | {r['pr_auc']:>6.4f} | {r['des']['zero-riscy']:>6.4f} | {r['des']['openc910-1']:>6.4f} | {r['des']['Vortex-large']:>6.4f}")
    txt = "\n".join(lines) + "\n"
    print(txt, flush=True); open(f"{out}/idea3_4_summary.txt", "w").write(txt)
    json.dump(res, open(f"{out}/idea3_4_summary.json", "w"), indent=2)

    # Plot Idea 3 Ablation + Idea 4 Dev Curve
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ab = res[:4]
    lbls = ["GPDL\n+MSE", "GPDL\n+Comp", "ResCBAM\n+MSE", "ResCBAM\n+Comp(v1)"]
    x = np.arange(len(ab))
    ax[0].bar(x - 0.18, [r["nrms"] for r in ab], 0.35, label="Global NRMS (down)", color="#1f77b4")
    ax[0].bar(x + 0.18, [r["peak"] for r in ab], 0.35, label="Hotspot Peak RMSE (down)", color="#ff7f0e")
    ax[0].set_xticks(x); ax[0].set_xticklabels(lbls); ax[0].set_title("(a) 2x2 Architecture vs. Loss Ablation")
    ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)

    if os.path.exists("work_dir/idea4_rescbam_v2/dev_history.json"):
        dh = json.load(open("work_dir/idea4_rescbam_v2/dev_history.json"))
        its = [d["iter"]/1000 for d in dh]
        ax[1].plot(its, [d["dev_nrms"] for d in dh], "-o", label="Dev NRMS (down)", color="#2ca02c")
        ax[1].plot(its, [d["dev_peak"] for d in dh], "-s", label="Dev Hotspot Peak RMSE (down)", color="#d62728")
        ax[1].set_xlabel("Training Iterations (k)"); ax[1].set_title("(b) ResCBAM v2 Held-Out Dev Trajectory")
        ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(f"{out}/idea3_4_plots.pdf", dpi=300); fig.savefig(f"{out}/idea3_4_plots.png", dpi=300); plt.close(fig)

if __name__ == "__main__":
    main()
