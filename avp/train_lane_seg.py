"""Milestone 3b: train the lane-marking segmentation U-Net on BDD100K lane masks.

    python -m avp.data.bdd_lane_masks --labels .../lane_train.json --out data/lane_masks/train --limit 10000
    python -m avp.data.bdd_lane_masks --labels .../lane_val.json   --out data/lane_masks/val   --limit 1000
    python -m avp.train_lane_seg --images data/bdd100k/images/100k --masks data/lane_masks --epochs 10
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from avp.perception.lanes_seg import INPUT_WH, build_lane_model, preprocess


class LaneDataset(Dataset):
    def __init__(self, img_dir: Path, mask_dir: Path, augment: bool):
        self.items = [(img_dir / (m.stem + ".jpg"), m) for m in sorted(mask_dir.glob("*.png"))
                      if (img_dir / (m.stem + ".jpg")).exists()]
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        img = cv2.imread(str(ip))
        mask = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), INPUT_WH, interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]           # roads are ~mirror-symmetric
            img = cv2.convertScaleAbs(img, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-30, 30))
        x = torch.from_numpy(preprocess(np.ascontiguousarray(img))[0])
        y = torch.from_numpy((mask > 127).astype(np.float32))[None]
        return x, y


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp = fp = fn = 0.0
    for x, y in loader:
        pred = (torch.sigmoid(model(x.to(device))) > 0.5).float()
        y = y.to(device)
        tp += (pred * y).sum().item()
        fp += (pred * (1 - y)).sum().item()
        fn += ((1 - pred) * y).sum().item()
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"iou": tp / max(1, tp + fp + fn), "precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path, help="BDD images/100k (with train/ val/)")
    ap.add_argument("--masks", required=True, type=Path, help="folder with train/ val/ masks")
    ap.add_argument("--encoder", default="resnet18")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="models/lane_unet.pt")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = LaneDataset(a.images / "train", a.masks / "train", True)
    va = LaneDataset(a.images / "val", a.masks / "val", False)
    print(f"train={len(tr)} val={len(va)}")
    dl_tr = DataLoader(tr, a.batch, shuffle=True, num_workers=4, drop_last=True)
    dl_va = DataLoader(va, a.batch, num_workers=4)

    model = build_lane_model(a.encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl_tr))
    pos_weight = torch.tensor([10.0], device=device)  # lane pixels are ~2-3% of the image
    run = None
    if a.wandb:
        import wandb

        run = wandb.init(project="avp-perception", job_type="lane-seg", config=vars(a) | {"input_wh": INPUT_WH})

    best = -1.0
    for ep in range(a.epochs):
        model.train()
        for x, y in tqdm(dl_tr, desc=f"epoch {ep + 1}"):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        m = evaluate(model, dl_va, device)
        print(ep + 1, {k: round(v, 4) for k, v in m.items()})
        if run:
            run.log({"epoch": ep + 1, "loss": loss.item(), **{f"val/{k}": v for k, v in m.items()}})
        if m["iou"] > best:
            best = m["iou"]
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "encoder": a.encoder, "val": m}, a.out)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/lane_seg_val.json").write_text(json.dumps({"best_val_iou": best}, indent=2))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
