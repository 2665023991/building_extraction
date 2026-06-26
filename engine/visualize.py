"""Produce side-by-side visualizations: image | GT | pred for given tags.
Usage: python -m engine.visualize --tags unet_resnet34 deeplabv3p_resnet50 segformer_b2
              --cfgs configs/unet.yaml configs/deeplabv3p.yaml configs/segformer.yaml
              --split test --n 6
"""
import sys, argparse
from pathlib import Path
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.factory import build_model
from datasets.mass_dataset import tile_inference, _pair_files
from utils.config import load_config


def overlay_mask(rgb, mask, color=(255, 0, 0), alpha=0.45):
    out = rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    m = mask.astype(bool)
    out[m] = out[m] * (1 - alpha) + color_arr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--cfgs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6, help="Number of images to visualize.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert len(args.tags) == len(args.cfgs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg0 = load_config(args.cfgs[0])
    out = Path(args.out) if args.out else ROOT / cfg0["output_dir"] / "visualizations"
    out.mkdir(parents=True, exist_ok=True)

    pairs = _pair_files(ROOT / cfg0["dataset"]["root"], args.split)
    pairs = pairs[: args.n]

    # Build all models and load best ckpts
    models = []
    for tag, cfg_path in zip(args.tags, args.cfgs):
        cfg = load_config(cfg_path)
        ckpt = ROOT / cfg["checkpoints_dir"] / f"{tag}_best.pt"
        state = torch.load(ckpt, map_location=device, weights_only=False)
        m = build_model(cfg["model"]).to(device)
        m.load_state_dict(state["model"])
        m.eval()
        models.append((tag, cfg, m))

    for i, (sat_p, msk_p) in enumerate(pairs):
        from datasets.mass_dataset import _read_tiff
        sat = _read_tiff(sat_p)
        msk = _read_tiff(msk_p)
        if msk.ndim == 3: msk = msk.max(axis=-1)
        msk_bin = (msk > 127).astype(np.uint8)
        rgb = cv2.cvtColor(sat[..., :3], cv2.COLOR_BGR2RGB)

        ncols = 2 + len(models)
        fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4))
        axes[0].imshow(rgb); axes[0].set_title("Image"); axes[0].axis("off")
        axes[1].imshow(overlay_mask(rgb, msk_bin, color=(0, 255, 0)))
        axes[1].set_title("Ground Truth"); axes[1].axis("off")
        for j, (tag, cfg, m) in enumerate(models):
            prob = tile_inference(m, sat, crop=cfg["eval"]["crop"],
                                  stride=cfg["eval"]["stride"], device=device)
            pred = (prob >= cfg["eval"]["threshold"]).astype(np.uint8)
            axes[2 + j].imshow(overlay_mask(rgb, pred, color=(255, 0, 0)))
            axes[2 + j].set_title(tag); axes[2 + j].axis("off")
        fig.suptitle(sat_p.name, fontsize=10)
        fig.tight_layout()
        save_to = out / f"{args.split}_{i:02d}_{sat_p.stem}.png"
        fig.savefig(save_to, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[viz] {save_to}")


if __name__ == "__main__":
    main()
