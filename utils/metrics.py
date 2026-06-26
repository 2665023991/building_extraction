"""Pixel-level segmentation metrics for binary building extraction."""
import numpy as np
import cv2


def _confusion(pred: np.ndarray, target: np.ndarray):
    pred = pred.astype(bool); target = target.astype(bool)
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    tn = int(np.logical_and(~pred, ~target).sum())
    return tp, fp, fn, tn


class SegMetrics:
    """Accumulates TP/FP/FN/TN over a dataset for binary segmentation."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.bf_match_pred = 0; self.bf_pred_total = 0
        self.bf_match_gt = 0;   self.bf_gt_total = 0

    def update(self, pred: np.ndarray, target: np.ndarray, dilate_px: int = 2):
        tp, fp, fn, tn = _confusion(pred, target)
        self.tp += tp; self.fp += fp; self.fn += fn; self.tn += tn
        # Boundary F1
        bp, bg = _boundary_masks(pred, target)
        if bp.any() or bg.any():
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*dilate_px+1, 2*dilate_px+1))
            bp_d = cv2.dilate(bp.astype(np.uint8), kernel) > 0
            bg_d = cv2.dilate(bg.astype(np.uint8), kernel) > 0
            self.bf_match_pred += int(np.logical_and(bp, bg_d).sum())
            self.bf_pred_total += int(bp.sum())
            self.bf_match_gt   += int(np.logical_and(bg, bp_d).sum())
            self.bf_gt_total   += int(bg.sum())

    def compute(self):
        eps = 1e-12
        p = self.tp / (self.tp + self.fp + eps)
        r = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * p * r / (p + r + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        acc = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        # Boundary-F1
        bp = self.bf_match_pred / (self.bf_pred_total + eps)
        br = self.bf_match_gt / (self.bf_gt_total + eps)
        bf = 2 * bp * br / (bp + br + eps)
        return {"precision": p, "recall": r, "f1": f1, "iou": iou,
                "accuracy": acc, "bf": bf}


def _boundary_masks(pred: np.ndarray, target: np.ndarray):
    """Get 1-pixel boundary masks via morphological gradient."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    p8 = pred.astype(np.uint8); g8 = target.astype(np.uint8)
    bp = cv2.morphologyEx(p8, cv2.MORPH_GRADIENT, k) > 0
    bg = cv2.morphologyEx(g8, cv2.MORPH_GRADIENT, k) > 0
    return bp, bg
