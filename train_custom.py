import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from datasets.build_dataset import build_dataset
from models.res_cbam_gpdl import ResCBAM_GPDL
from utils.configs import Parser
from train import CosineRestartLr

torch.backends.cudnn.benchmark = True

class MetricAlignedCongestionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1  = nn.L1Loss()

    def ssim_loss(self, pred, target):
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        mu_x = F.avg_pool2d(pred, 11, 1, 5)
        mu_y = F.avg_pool2d(target, 11, 1, 5)
        mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
        sig_x2 = F.avg_pool2d(pred ** 2, 11, 1, 5) - mu_x2
        sig_y2 = F.avg_pool2d(target ** 2, 11, 1, 5) - mu_y2
        sig_xy = F.avg_pool2d(pred * target, 11, 1, 5) - mu_xy
        ssim_map = ((2 * mu_xy + C1) * (2 * sig_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2) + 1e-6)
        return 1.0 - torch.clamp(ssim_map.mean(), 0.0, 1.0)

    def grad_loss(self, pred, target):
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)

    def forward(self, pred, target):
        p, t = pred.float(), target.float()
        return self.mse(p, t) + 0.5 * self.l1(p, t) + 0.2 * self.ssim_loss(p, t) + 0.1 * self.grad_loss(p, t)

def checkpoint(model, epoch, save_path):
    os.makedirs(save_path, exist_ok=True)
    model_out_path = os.path.join(save_path, f"model_iters_{epoch}.pth")
    torch.save({"state_dict": model.state_dict()}, model_out_path)
    print("Checkpoint saved to", model_out_path)

def train():
    argp = Parser()
    arg = argp.parser.parse_args()
    arg_dict = vars(arg)
    if arg.arg_file is not None:
        with open(arg.arg_file, "rt") as f:
            arg_dict.update(json.load(f))

    arg_dict["ann_file"] = arg_dict["ann_file_train"]
    arg_dict["test_mode"] = False
    print("===> Loading datasets")
    dataset = build_dataset(arg_dict)

    print("===> Building Custom ResCBAM_GPDL model (AMP + cuDNN Benchmark Enabled)")
    model = ResCBAM_GPDL(in_channels=arg_dict.get("in_channels", 3), out_channels=arg_dict.get("out_channels", 1))
    model.init_weights()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"===> ResCBAM_GPDL Trainable Parameters: {total_params:,} ({total_params/1e6:.3f} M)")
    if not arg_dict["cpu"]:
        model = model.cuda()

    amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    print(f"===> Using Tensor Core Mixed Precision: {amp_dtype}")

    loss_fn = MetricAlignedCongestionLoss()
    optimizer = optim.AdamW(model.parameters(), lr=arg_dict["lr"], betas=(0.9, 0.999), weight_decay=arg_dict["weight_decay"])
    cosine_lr = CosineRestartLr(arg_dict["lr"], [arg_dict["max_iters"]], [1], 1e-7)
    cosine_lr.set_init_lr(optimizer)

    epoch_loss = 0
    iter_num = 0
    print_freq = 100
    save_freq = 10000

    while iter_num < arg_dict["max_iters"]:
        with tqdm(total=print_freq) as bar:
            for feature, label, _ in dataset:
                input = feature.cuda(non_blocking=True)
                target = label.cuda(non_blocking=True)
                regular_lr = cosine_lr.get_regular_lr(iter_num)
                cosine_lr._set_lr(optimizer, regular_lr)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    prediction = model(input)
                    pixel_loss = loss_fn(prediction, target)

                epoch_loss += pixel_loss.item()
                scaler.scale(pixel_loss).backward()
                scaler.step(optimizer)
                scaler.update()

                iter_num += 1
                bar.update(1)
                if iter_num % print_freq == 0:
                    break

        print("===> Iters[{}]({}/{}): Loss: {:.4f}".format(iter_num, iter_num, arg_dict["max_iters"], epoch_loss / print_freq))
        if iter_num % save_freq == 0:
            checkpoint(model, iter_num, arg_dict["save_path"])
        epoch_loss = 0

if __name__ == "__main__":
    train()
