"""BCE + Dice loss for binary segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_w: float = 1.0, dice_w: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.bce_w = bce_w
        self.dice_w = dice_w
        self.smooth = smooth

    def forward(self, logits, target):
        # logits: (B, 1, H, W); target: (B, 1, H, W) in {0,1}
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        return self.bce_w * bce + self.dice_w * dice.mean()
