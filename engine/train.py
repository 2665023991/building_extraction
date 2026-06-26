"""Training entry: python -m engine.train --cfg configs/unet.yaml"""
import os, sys, time, json, argparse, math, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets.mass_dataset import MassBuildings, tile_inference
from models.factory import build_model
from losses.bce_dice import BCEDiceLoss
from utils.metrics import SegMetrics
from utils.config import load_config


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def poly_lr(it, total_it, base_lr, power=0.9, warmup_it=0):
    if it < warmup_it:
        return base_lr * (it + 1) / max(1, warmup_it)
    p = (it - warmup_it) / max(1, total_it - warmup_it)
    return base_lr * (1 - p) ** power


def evaluate(model, split_root, split, crop, stride, thr, device, max_images=None):
    """Tile-inference evaluation on full-size images."""
    import cv2
    from datasets.mass_dataset import _pair_files
    pairs = _pair_files(Path(split_root), split)
    if max_images:
        pairs = pairs[:max_images]
    metrics = SegMetrics()
    for sat_p, msk_p in pairs:
        from datasets.mass_dataset import _read_tiff
        sat = _read_tiff(sat_p)
        msk = _read_tiff(msk_p)
        if msk.ndim == 3:
            msk = msk.max(axis=-1)
        msk_bin = (msk > 127).astype(np.uint8)
        prob = tile_inference(model, sat, crop=crop, stride=stride, device=device)
        pred = (prob >= thr).astype(np.uint8)
        # Ignore invalid (pure white / pure black) regions of the satellite tile
        rgb = sat[..., :3]
        invalid = np.logical_or(np.all(rgb == 255, axis=-1),
                                np.all(rgb == 0, axis=-1))
        pred[invalid] = 0; msk_bin[invalid] = 0
        metrics.update(pred, msk_bin)
    return metrics.compute()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--tag", default=None, help="Run name; defaults to model name.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--val-max", type=int, default=None,
                        help="Limit num val images for speed during training.")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    tag = args.tag or cfg["model"]
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / cfg["output_dir"] / tag
    ckpt_dir = ROOT / cfg["checkpoints_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[cfg] {json.dumps(cfg, indent=2, ensure_ascii=False)}")
    print(f"[device] {device} | tag={tag}")

    # --- data ---
    train_ds = MassBuildings(
        ROOT / cfg["dataset"]["root"], "train",
        crop_size=cfg["dataset"]["crop_size"],
        samples_per_image=cfg["dataset"]["samples_per_image"],
        augment=True,
        valid_pixel_thresh=cfg["dataset"]["valid_pixel_thresh"],
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
        num_workers=cfg["train"]["num_workers"], pin_memory=True, drop_last=True,
    )
    print(f"[data] train pairs={len(train_ds.pairs)} samples/epoch={len(train_ds)}")

    # --- model / loss / opt ---
    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {cfg['model']} params={n_params:.2f}M")

    loss_fn = BCEDiceLoss(cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"])
    optim = torch.optim.AdamW(model.parameters(),
                              lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scaler = GradScaler(enabled=cfg["train"]["amp"])

    epochs = cfg["train"]["epochs"]
    iters_per_epoch = len(train_loader)
    total_it = epochs * iters_per_epoch
    warmup_it = cfg["train"]["warmup_epochs"] * iters_per_epoch
    base_lr = cfg["train"]["lr"]

    history = []
    best_iou = -1.0
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0; n_seen = 0
        ep_t0 = time.time()
        for it_in_ep, (imgs, msks) in enumerate(train_loader):
            it = ep * iters_per_epoch + it_in_ep
            lr = poly_lr(it, total_it, base_lr, cfg["train"]["poly_power"], warmup_it)
            for pg in optim.param_groups: pg["lr"] = lr

            imgs = imgs.to(device, non_blocking=True)
            msks = msks.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with autocast(enabled=cfg["train"]["amp"]):
                logits = model(imgs)
                loss = loss_fn(logits, msks)
            scaler.scale(loss).backward()
            if cfg["train"]["grad_clip"]:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            scaler.step(optim)
            scaler.update()
            ep_loss += loss.item() * imgs.size(0); n_seen += imgs.size(0)
            if (it_in_ep + 1) % cfg["train"]["log_every"] == 0:
                print(f"  ep{ep+1}/{epochs} it{it_in_ep+1}/{iters_per_epoch}"
                      f" lr={lr:.2e} loss={ep_loss/n_seen:.4f}")

        ep_time = time.time() - ep_t0
        train_loss = ep_loss / n_seen
        print(f"[epoch {ep+1}] train_loss={train_loss:.4f} time={ep_time:.1f}s")

        # validation
        if (ep + 1) % cfg["train"]["val_every"] == 0:
            val_t0 = time.time()
            val_m = evaluate(model,
                             ROOT / cfg["dataset"]["root"], "val",
                             cfg["eval"]["crop"], cfg["eval"]["stride"],
                             cfg["eval"]["threshold"], device,
                             max_images=args.val_max)
            val_time = time.time() - val_t0
            print(f"[val] IoU={val_m['iou']*100:.2f} F1={val_m['f1']*100:.2f} "
                  f"P={val_m['precision']*100:.2f} R={val_m['recall']*100:.2f} "
                  f"BF={val_m['bf']*100:.2f} time={val_time:.1f}s")
            history.append({
                "epoch": ep + 1, "train_loss": train_loss,
                "val": val_m, "ep_time": ep_time, "lr": lr,
            })
            if val_m["iou"] > best_iou:
                best_iou = val_m["iou"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep + 1,
                            "val": val_m},
                           ckpt_dir / f"{tag}_best.pt")
                print(f"  -> saved best (IoU={best_iou*100:.2f})")
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)

    total_time = time.time() - t0
    print(f"[done] {tag} total {total_time/60:.1f} min, best val IoU={best_iou*100:.2f}")
    # save final too
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epochs},
               ckpt_dir / f"{tag}_final.pt")


if __name__ == "__main__":
    main()
