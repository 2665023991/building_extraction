"""Test-set evaluation with full metrics + complexity + timing.
Usage: python -m engine.evaluate --tag unet_resnet34 [--cfg configs/unet.yaml]
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.factory import build_model
from datasets.mass_dataset import tile_inference, _pair_files
from utils.metrics import SegMetrics
from utils.config import load_config


def measure_complexity(model, device, hw=(512, 512)):
    """Returns (params_M, flops_G)."""
    p = sum(x.numel() for x in model.parameters()) / 1e6
    flops = None
    try:
        from torch.profiler import profile, ProfilerActivity
        x = torch.randn(1, 3, *hw, device=device)
        model.eval()
        with torch.no_grad():
            with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
                         with_flops=True) as prof:
                _ = model(x)
        total = sum(e.flops for e in prof.key_averages() if e.flops)
        flops = total / 1e9
    except Exception as e:
        print(f"[warn] FLOPs measurement failed: {e}")
    return p, flops


def measure_latency(model, device, hw=(512, 512), warmup=5, runs=30):
    model.eval()
    x = torch.randn(1, 3, *hw, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x); torch.cuda.synchronize() if device.type == "cuda" else None
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    ms = elapsed * 1000 / runs
    return ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--ckpt", default=None,
                        help="Override checkpoint path (default: checkpoints/<tag>_best.pt)")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.ckpt or (ROOT / cfg["checkpoints_dir"] / f"{args.tag}_best.pt")
    ckpt = Path(ckpt)
    print(f"[load] {ckpt}")
    state = torch.load(ckpt, map_location=device, weights_only=False)

    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(state["model"])
    print(f"[ckpt] best epoch {state.get('epoch','?')} val={state.get('val',{})}")

    # complexity / latency
    params_M, flops_G = measure_complexity(model, device, hw=(512, 512))
    latency_ms = measure_latency(model, device, hw=(512, 512))
    print(f"[complexity] params={params_M:.2f}M FLOPs={flops_G}G latency={latency_ms:.2f}ms@512")

    # test evaluation
    import cv2
    pairs = _pair_files(ROOT / cfg["dataset"]["root"], args.split)
    print(f"[test] {len(pairs)} images")
    metrics = SegMetrics()
    per_image = []
    for sat_p, msk_p in pairs:
        from datasets.mass_dataset import _read_tiff
        sat = _read_tiff(sat_p)
        msk = _read_tiff(msk_p)
        if msk.ndim == 3: msk = msk.max(axis=-1)
        msk_bin = (msk > 127).astype(np.uint8)
        prob = tile_inference(model, sat, crop=cfg["eval"]["crop"],
                               stride=cfg["eval"]["stride"], device=device)
        pred = (prob >= cfg["eval"]["threshold"]).astype(np.uint8)
        rgb = sat[..., :3]
        invalid = np.logical_or(np.all(rgb == 255, axis=-1),
                                np.all(rgb == 0, axis=-1))
        pred[invalid] = 0; msk_bin[invalid] = 0
        m = SegMetrics(); m.update(pred, msk_bin)
        per_image.append({"name": sat_p.name, **m.compute()})
        metrics.update(pred, msk_bin)

    agg = metrics.compute()
    print(f"[{args.split}] IoU={agg['iou']*100:.2f} F1={agg['f1']*100:.2f} "
          f"P={agg['precision']*100:.2f} R={agg['recall']*100:.2f} BF={agg['bf']*100:.2f}")

    out = ROOT / cfg["output_dir"] / args.tag
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "tag": args.tag,
        "model": cfg["model"],
        "ckpt": str(ckpt),
        "best_epoch": state.get("epoch"),
        "complexity": {"params_M": params_M, "flops_G": flops_G,
                       "latency_ms_512": latency_ms,
                       "throughput_img_s": 1000.0 / latency_ms if latency_ms else None},
        f"{args.split}_metrics": agg,
        f"{args.split}_per_image": per_image,
    }
    with open(out / f"{args.split}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[save] {out/('{args.split}_metrics.json')}")


if __name__ == "__main__":
    main()
