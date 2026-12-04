import os, glob, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets.congestion_dataset import CongestionDataset
from models.gpdl import GPDL
from models.res_cbam_gpdl import ResCBAM_GPDL

def load_m(model, root, dev):
    matches = sorted(glob.glob(f"{root}/**/*50000*.pth", recursive=True) or glob.glob(f"{root}/*.pth"))
    p = matches[-1]
    print(f"Loaded: {p}", flush=True)
    sd = torch.load(p, map_location=dev)
    sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    return model.eval()

def hist_stats(pos_h, neg_h):
    tp, fp = np.cumsum(pos_h[::-1]), np.cumsum(neg_h[::-1])
    rec, fpr = tp / max(tp[-1], 1.0), fp / max(fp[-1], 1.0)
    prec = tp / np.maximum(tp + fp, 1e-12)
    r_pr, p_pr = np.r_[0.0, rec], np.r_[1.0, prec]
    f_roc, t_roc = np.r_[0.0, fpr], np.r_[0.0, rec]
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    bi = int(np.argmax(f1))
    iou = tp[bi] / max(tp[bi] + fp[bi] + (tp[-1] - tp[bi]), 1e-12)
    return dict(fpr=f_roc, tpr=t_roc, rec=r_pr, prec=p_pr,
                roc_auc=float(trap(t_roc, f_roc)), pr_auc=float(trap(p_pr, r_pr)),
                f1=float(f1[bi]), iou=float(iou))

@torch.no_grad()
def main():
    out_dir = "work_dir/idea1_outputs"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open("n14_full_args.json"))
    loader = DataLoader(CongestionDataset(cfg["ann_file_test"], cfg["dataroot"], test_mode=True),
                        batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    gpdl = load_m(GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/n14_gpdl", dev)
    cust = load_m(ResCBAM_GPDL(in_channels=3, out_channels=1).to(dev), "work_dir/n14_rescbam_gpdl", dev)

    attn_buf, hooks = {}, []
    for name, mod in cust.named_modules():
        if mod.__class__.__name__ == "SpatialAttention":
            for sub in mod.modules():
                if isinstance(sub, nn.Conv2d) and sub.out_channels == 1:
                    hooks.append(sub.register_forward_hook(
                        lambda m, i, o, k=name: attn_buf.__setitem__(k, torch.sigmoid(o.detach().float()))))

    bins, q = 2000, 0.95
    gp, gn, cp, cn = [torch.zeros(bins, device=dev, dtype=torch.float64) for _ in range(4)]
    g_nrms, c_nrms, g_pk, c_pk, g_top, c_top, gal = [], [], [], [], [], [], {}

    for feat, target, paths in loader:
        feat, target = feat.to(dev), target.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pg, pc = gpdl(feat).float().clamp(0, 1), cust(feat).float().clamp(0, 1)
        amap = F.interpolate(attn_buf[sorted(attn_buf, key=lambda k: attn_buf[k].shape[-1])[-1]],
                             size=(256, 256), mode="bilinear", align_corners=False) if attn_buf else None
        B = feat.size(0)
        ft, fg, fc = target.view(B, -1), pg.view(B, -1), pc.view(B, -1)
        den = (ft.max(1).values - ft.min(1).values).clamp(min=1e-6)
        ng, nc = torch.sqrt(((fg - ft) ** 2).mean(1)) / den, torch.sqrt(((fc - ft) ** 2).mean(1)) / den
        g_nrms.extend(ng.cpu().tolist()); c_nrms.extend(nc.cpu().tolist())
        pos = (ft >= torch.quantile(ft, q, dim=1, keepdim=True)) & (ft > 1e-4)
        cnt = pos.sum(1).clamp(min=1).float()
        g_top.extend((((fg >= torch.quantile(fg, q, dim=1, keepdim=True)) & pos).sum(1).float() / cnt).cpu().tolist())
        c_top.extend((((fc >= torch.quantile(fc, q, dim=1, keepdim=True)) & pos).sum(1).float() / cnt).cpu().tolist())
        for i in range(B):
            m = pos[i]
            if m.sum() > 0:
                g_pk.append(float(torch.sqrt(((fg[i][m] - ft[i][m]) ** 2).mean()).cpu()))
                c_pk.append(float(torch.sqrt(((fc[i][m] - ft[i][m]) ** 2).mean()).cpu()))
            des = os.path.basename(str(paths[i])).split("_freq_")[0]
            gain = float(ng[i] - nc[i])
            if des not in gal or gain > gal[des]["gain"]:
                gal[des] = dict(gain=gain, des=des, f=feat[i].cpu().numpy(), gt=target[i, 0].cpu().numpy(),
                                g=pg[i, 0].cpu().numpy(), c=pc[i, 0].cpu().numpy(),
                                a=amap[i, 0].cpu().numpy() if amap is not None else np.zeros((256, 256)))
        gp += torch.histc(fg[pos], bins, 0, 1); gn += torch.histc(fg[~pos], bins, 0, 1)
        cp += torch.histc(fc[pos], bins, 0, 1); cn += torch.histc(fc[~pos], bins, 0, 1)

    for h in hooks: h.remove()
    gs, cs = hist_stats(gp.cpu().numpy(), gn.cpu().numpy()), hist_stats(cp.cpu().numpy(), cn.cpu().numpy())
    txt = (f"\n=== IDEA 1: TOP-5% HOTSPOT METRICS (N={len(g_nrms)}) ===\n"
           f"Global NRMS (down):      GPDL={np.mean(g_nrms):.4f} | Ours={np.mean(c_nrms):.4f}\n"
           f"Hotspot Peak RMSE(down): GPDL={np.mean(g_pk):.4f} | Ours={np.mean(c_pk):.4f}\n"
           f"Top-5% Capture (up):     GPDL={np.mean(g_top)*100:.2f}% | Ours={np.mean(c_top)*100:.2f}%\n"
           f"Best Hotspot F1 (up):    GPDL={gs['f1']:.4f} | Ours={cs['f1']:.4f}\n"
           f"Hotspot IoU (up):        GPDL={gs['iou']:.4f} | Ours={cs['iou']:.4f}\n"
           f"Hotspot PR-AUC (up):     GPDL={gs['pr_auc']:.4f} | Ours={cs['pr_auc']:.4f}\n"
           f"Hotspot ROC-AUC (up):    GPDL={gs['roc_auc']:.4f} | Ours={cs['roc_auc']:.4f}\n")
    print(txt, flush=True); open(f"{out_dir}/idea1_metrics.txt", "w").write(txt)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(cs["rec"], cs["prec"], lw=2, label=f"ResCBAM-GPDL (PR-AUC={cs['pr_auc']:.3f})")
    ax[0].plot(gs["rec"], gs["prec"], "--", lw=2, label=f"GPDL (PR-AUC={gs['pr_auc']:.3f})")
    ax[0].set_title("(a) Top-5% Hotspot Precision-Recall"); ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(cs["fpr"], cs["tpr"], lw=2, label=f"ResCBAM-GPDL (ROC-AUC={cs['roc_auc']:.3f})")
    ax[1].plot(gs["fpr"], gs["tpr"], "--", lw=2, label=f"GPDL (ROC-AUC={gs['roc_auc']:.3f})")
    ax[1].set_title("(b) Top-5% Hotspot ROC"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(f"{out_dir}/idea1_hotspot_curves.pdf", dpi=300); fig.savefig(f"{out_dir}/idea1_hotspot_curves.png", dpi=300); plt.close(fig)

    top_items = sorted(gal.values(), key=lambda x: x["gain"], reverse=True)[:3]
    fig, axes = plt.subplots(len(top_items), 6, figsize=(15, 2.6 * len(top_items)))
    if len(top_items) == 1: axes = np.expand_dims(axes, 0)
    titles = ["Floorplan+RUDY", "Ground Truth", "GPDL", "ResCBAM-GPDL", "Error Saved", "CBAM Attention"]
    for r, it in enumerate(top_items):
        vm = max(float(np.percentile(it["gt"], 99.5)), 0.35)
        panels = [(np.clip(0.55*it["f"][1]+0.45*it["f"][0], 0, 1), "magma", 0, 1),
                  (it["gt"], "inferno", 0, vm), (it["g"], "inferno", 0, vm), (it["c"], "inferno", 0, vm),
                  (np.abs(it["g"]-it["gt"])-np.abs(it["c"]-it["gt"]), "RdBu", -0.25, 0.25),
                  (it["a"], "viridis", float(it["a"].min()), float(it["a"].max()+1e-6))]
        for c, (im_arr, cm, v0, v1) in enumerate(panels):
            im = axes[r, c].imshow(im_arr, cmap=cm, vmin=v0, vmax=v1)
            if r == 0: axes[r, c].set_title(titles[c], fontsize=9.5, fontweight="bold")
            if c == 0: axes[r, c].set_ylabel(it["des"], fontsize=9.5, fontweight="bold")
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            plt.colorbar(im, ax=axes[r, c], fraction=0.046, pad=0.03)
    plt.tight_layout(); fig.savefig(f"{out_dir}/idea1_attention_gallery.pdf", dpi=300); fig.savefig(f"{out_dir}/idea1_attention_gallery.png", dpi=300); plt.close(fig)
    print(f"Saved all Idea 1 outputs in {out_dir}/", flush=True)

if __name__ == "__main__":
    main()
