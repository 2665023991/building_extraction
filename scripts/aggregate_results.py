"""Aggregate per-model JSON results into one summary used by the report."""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAGS = [
    ("unet_resnet34",       "U-Net (ResNet-34)"),
    ("deeplabv3p_resnet50", "DeepLabV3+ (ResNet-50)"),
    ("segformer_b2",        "SegFormer-B2"),
]


def fmt_pct(x):
    return f"{x*100:.2f}" if x is not None else "--"


def main():
    out_dir = ROOT / "outputs"
    rows = []
    for tag, pretty in TAGS:
        f = out_dir / tag / "test_metrics.json"
        if not f.exists():
            print(f"[warn] {f} missing"); continue
        with open(f, "r", encoding="utf-8") as fp:
            d = json.load(fp)
        m = d["test_metrics"]; c = d["complexity"]
        rows.append({
            "tag": tag, "pretty": pretty, "best_epoch": d["best_epoch"],
            "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "iou": m["iou"], "bf": m["bf"], "acc": m["accuracy"],
            "params_M": c["params_M"], "flops_G": c["flops_G"],
            "latency_ms": c["latency_ms_512"], "throughput": c["throughput_img_s"],
        })

    summary = {"rows": rows}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # Print LaTeX-ready tables
    print("\n%--- Pixel-level metrics table ---")
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    print(r"\textbf{方法} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{IoU} & \textbf{BF} \\")
    print(r"\midrule")
    for r in rows:
        is_best = r["iou"] == max(x["iou"] for x in rows)
        bf_best = r["bf"] == max(x["bf"] for x in rows)
        def b(v, hit): return rf"\textbf{{{fmt_pct(v)}}}" if hit else fmt_pct(v)
        print(rf"{r['pretty']} & {b(r['precision'], False)} & {b(r['recall'], False)} & "
              rf"{b(r['f1'], is_best)} & {b(r['iou'], is_best)} & {b(r['bf'], bf_best)} \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")

    print("\n%--- Complexity / efficiency table ---")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"\textbf{方法} & \textbf{Params (M)} & \textbf{FLOPs (G)} & \textbf{Inference (ms)} & \textbf{Throughput (img/s)} \\")
    print(r"\midrule")
    for r in rows:
        flops_str = f"{r['flops_G']:.1f}" if r["flops_G"] else "--"
        print(rf"{r['pretty']} & {r['params_M']:.1f} & {flops_str} & "
              rf"{r['latency_ms']:.1f} & {r['throughput']:.1f} \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")

    print("\n[ok] summary written to", out_dir / "summary.json")


if __name__ == "__main__":
    main()
