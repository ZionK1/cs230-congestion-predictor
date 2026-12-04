import os, sys, json, argparse, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from datasets.congestion_dataset import CongestionDataset
from models.gpdl import GPDL
from models.res_cbam_gpdl import ResCBAM_GPDL
from utils.configs import Parser
from train import CosineRestartLr
from train_custom import MetricAlignedCongestionLoss

torch.backends.cudnn.benchmark = True

class HotspotCongestionLoss(MetricAlignedCongestionLoss):
    def forward(self, pred, target):
        p, t = pred.float(), target.float()
        with torch.no_grad():
            B = t.size(0)
            q95 = torch.quantile(t.view(B, -1), 0.95, dim=1).view(B, 1, 1, 1)
            hot = ((t >= q95) & (t > 1e-4)).float()
            w = 1.0 + 2.0 * t + 1.5 * hot
        w_mse = (w * (p - t) ** 2).mean()
        w_l1  = (w * (p - t).abs()).mean()
        return w_mse + 0.5 * w_l1 + 0.2 * self.ssim_loss(p, t) + 0.1 * self.grad_loss(p, t)

def augment_d4(x, y):
    x, y = x.clone(), y.clone()
    for i in range(x.size(0)):
        if torch.rand(1).item() < 0.5:
            x[i], y[i] = torch.flip(x[i], [-1]), torch.flip(y[i], [-1])
        if torch.rand(1).item() < 0.5:
            x[i], y[i] = torch.flip(x[i], [-2]), torch.flip(y[i], [-2])
        if torch.rand(1).item() < 0.5:
            x[i], y[i] = x[i].transpose(-2, -1).clone(), y[i].transpose(-2, -1).clone()
    return x.contiguous(), y.contiguous()

@torch.no_grad()
def eval_dev(model, loader):
    model.eval()
    nrms_l, peak_l, top5_l = [], [], []
    for feat, target, _ in loader:
        feat, target = feat.cuda(), target.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(feat).float().clamp(0, 1)
        B = feat.size(0)
        ft, fp = target.view(B, -1), pred.view(B, -1)
        den = (ft.max(1).values - ft.min(1).values).clamp(min=1e-6)
        nrms_l.append((torch.sqrt(((fp - ft) ** 2).mean(1)) / den).cpu().numpy())
        pos = (ft >= torch.quantile(ft, 0.95, dim=1, keepdim=True)) & (ft > 1e-4)
        cnt = pos.sum(1).clamp(min=1).float()
        peak_l.append(torch.sqrt((((fp - ft) ** 2) * pos.float()).sum(1) / cnt).cpu().numpy())
        p_pos = fp >= torch.quantile(fp, 0.95, dim=1, keepdim=True)
        top5_l.append(((p_pos & pos).sum(1).float() / cnt).cpu().numpy())
    model.train()
    return float(np.concatenate(nrms_l).mean()), float(np.concatenate(peak_l).mean()), float(np.concatenate(top5_l).mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpdl_comp", "rescbam_mse", "rescbam_v2"])
    ap.add_argument("--save_path", required=True)
    cli = ap.parse_args()

    sys.argv = [sys.argv[0]]
    base_arg = vars(Parser().parser.parse_args([]))
    base_arg.update(json.load(open("n14_full_args.json")))
    os.makedirs(cli.save_path, exist_ok=True)

    train_csv = "./files/train_N14_90.csv" if cli.mode == "rescbam_v2" else base_arg["ann_file_train"]
    ds = CongestionDataset(train_csv, base_arg["dataroot"], test_mode=False)

    sampler, shuffle = None, True
    if cli.mode == "rescbam_v2":
        lines = [l.strip() for l in open(train_csv) if l.strip()]
        weights = [3.0 if ("Vortex" in l or "nvdla" in l) else 1.0 for l in lines]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False

    loader = DataLoader(ds, batch_size=base_arg["batch_size"], shuffle=shuffle, sampler=sampler,
                        num_workers=2, pin_memory=True, drop_last=True)
    dev_loader = DataLoader(CongestionDataset("./files/dev_N14_10.csv", base_arg["dataroot"], test_mode=True),
                            batch_size=32, shuffle=False, num_workers=2, pin_memory=True) if cli.mode == "rescbam_v2" else None

    model = GPDL(in_channels=3, out_channels=1) if cli.mode == "gpdl_comp" else ResCBAM_GPDL(in_channels=3, out_channels=1)
    try: model.init_weights()
    except TypeError: pass
    model = model.cuda()

    loss_fn = nn.MSELoss() if cli.mode == "rescbam_mse" else (HotspotCongestionLoss() if cli.mode == "rescbam_v2" else MetricAlignedCongestionLoss())
    opt = optim.AdamW(model.parameters(), lr=base_arg["lr"], betas=(0.9, 0.999), weight_decay=base_arg["weight_decay"])
    sched = CosineRestartLr(base_arg["lr"], [base_arg["max_iters"]], [1], 1e-7)
    sched.set_init_lr(opt)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    print(f"=== Starting {cli.mode} -> {cli.save_path} (iters={base_arg['max_iters']}) ===", flush=True)
    it, running_loss, best_score, dev_hist = 0, 0.0, 1e9, []
    data_iter = iter(loader)

    while it < base_arg["max_iters"]:
        try: feat, label, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            feat, label, _ = next(data_iter)

        inp, tgt = feat.cuda(non_blocking=True), label.cuda(non_blocking=True)
        if cli.mode == "rescbam_v2":
            inp, tgt = augment_d4(inp, tgt)

        sched._set_lr(opt, sched.get_regular_lr(it))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(inp)
            loss = loss_fn(pred, tgt)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        running_loss += loss.item()
        it += 1
        if it % 500 == 0:
            print(f"[{cli.mode}] Iter {it}/{base_arg['max_iters']} | Train Loss: {running_loss/500:.4f}", flush=True)
            running_loss = 0.0
        if dev_loader is not None and it % 5000 == 0:
            dnrms, dpeak, dtop5 = eval_dev(model, dev_loader)
            tr_proxy = loss.item()
            dev_hist.append(dict(iter=it, train_loss=float(tr_proxy), dev_nrms=dnrms, dev_peak=dpeak, dev_top5=dtop5))
            json.dump(dev_hist, open(f"{cli.save_path}/dev_history.json", "w"), indent=2)
            print(f"  --> [DEV @ {it}] NRMS={dnrms:.4f} | PeakRMSE={dpeak:.4f} | Top5={dtop5*100:.2f}%", flush=True)
            score = dnrms + 0.25 * dpeak
            if score < best_score:
                best_score = score
                torch.save({"state_dict": model.state_dict(), "iter": it}, f"{cli.save_path}/best_dev_model.pth")
        if it % 10000 == 0:
            torch.save({"state_dict": model.state_dict()}, f"{cli.save_path}/model_iters_{it}.pth")
            print(f"Saved {cli.save_path}/model_iters_{it}.pth", flush=True)

if __name__ == "__main__":
    main()
