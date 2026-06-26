"""Plot validation IoU/F1 vs epoch for all three runs (for the report)."""
import sys, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

TAGS = [
    ("unet_resnet34",       "U-Net (ResNet-34)",        "tab:blue"),
    ("deeplabv3p_resnet50", "DeepLabV3+ (ResNet-50)",   "tab:orange"),
    ("segformer_b2",        "SegFormer-B2",             "tab:green"),
]


def load_history(tag):
    f = ROOT / "outputs" / tag / "history.json"
    if not f.exists(): return None
    with open(f, "r", encoding="utf-8") as fp:
        return json.load(fp)


def plot_metric(metric, ylabel, fname):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for tag, name, color in TAGS:
        h = load_history(tag)
        if not h: continue
        x = [e["epoch"] for e in h]
        y = [e["val"][metric] * 100 for e in h]
        ax.plot(x, y, "-o", label=name, color=color, markersize=4, linewidth=1.6)
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Validation {ylabel} on Massachusetts Buildings")
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"[plot] {OUT/fname}")


def plot_loss():
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for tag, name, color in TAGS:
        h = load_history(tag)
        if not h: continue
        x = [e["epoch"] for e in h]
        y = [e["train_loss"] for e in h]
        ax.plot(x, y, "-o", label=name, color=color, markersize=4, linewidth=1.6)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train loss (BCE+Dice)")
    ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Training loss vs epoch")
    fig.tight_layout(); fig.savefig(OUT / "train_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"[plot] {OUT/'train_loss.png'}")


if __name__ == "__main__":
    plot_metric("iou", "IoU (%)", "val_iou.png")
    plot_metric("f1",  "F1 (%)",  "val_f1.png")
    plot_metric("bf",  "Boundary-F1 (%)", "val_bf.png")
    plot_loss()
