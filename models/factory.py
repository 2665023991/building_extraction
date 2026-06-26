"""Factory for U-Net, DeepLabV3+, SegFormer-B2 (1-class building extraction)."""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def build_model(name: str, in_channels: int = 3, num_classes: int = 1):
    name = name.lower()
    if name == "unet_resnet34":
        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes,
        )
    if name == "deeplabv3p_resnet50":
        return smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes,
        )
    if name == "segformer_b2":
        return SegFormerB2(num_classes=num_classes)
    raise ValueError(f"Unknown model {name}")


class SegFormerB2(nn.Module):
    """SegFormer-B2 via HuggingFace transformers, adapted to 1-class output.

    Output is upsampled to the input spatial size (the HF SegFormer head returns
    feature at H/4 by default; we bilinearly upsample to (H, W) here).
    """

    def __init__(self, num_classes: int = 1):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation
        self.net = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b2",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

    def forward(self, x):
        out = self.net(pixel_values=x).logits  # (B, C, H/4, W/4)
        out = nn.functional.interpolate(out, size=x.shape[-2:],
                                        mode="bilinear", align_corners=False)
        return out
