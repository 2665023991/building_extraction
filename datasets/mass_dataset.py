"""Massachusetts Buildings Dataset loader."""
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _read_tiff(path: Path):
    # cv2.imread fails on Windows when the path contains non-ASCII chars.
    # Read bytes then decode.
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Failed to decode {path}")
    return img


def _pair_files(root: Path, split: str):
    sat_dir = root / split / "sat"
    map_dir = root / split / "map"
    sat = sorted(sat_dir.glob("*.tif*"))
    pairs = []
    for s in sat:
        # Mass dataset: sat is .tiff, mask is .tif with same stem
        m_candidates = list(map_dir.glob(s.stem + ".*"))
        m = next((p for p in m_candidates if p.suffix.lower() in (".tif", ".tiff")), None)
        if m is None:
            continue
        if s.stat().st_size < 1024 or m.stat().st_size < 256:
            continue
        pairs.append((s, m))
    return pairs


class MassBuildings(Dataset):
    """Massachusetts Buildings Dataset.

    Args:
        root: dataset root containing train/, val/, test/.
        split: one of 'train', 'val', 'test'.
        crop_size: random crop size for training; None for full image.
        samples_per_image: number of random crops per epoch per image (train only).
        augment: enable flips/rotations (train only).
    """

    def __init__(self, root, split: str = "train", crop_size=320,
                 samples_per_image: int = 8, augment: bool = True,
                 valid_pixel_thresh: float = 0.5):
        self.root = Path(root)
        self.split = split
        self.crop_size = crop_size
        self.samples_per_image = samples_per_image if split == "train" else 1
        self.augment = augment and split == "train"
        self.valid_pixel_thresh = valid_pixel_thresh
        self.pairs = _pair_files(self.root, split)
        if not self.pairs:
            raise RuntimeError(f"No samples found under {self.root}/{split}")

    def __len__(self):
        return len(self.pairs) * self.samples_per_image

    def _normalize(self, img_bgr: np.ndarray) -> np.ndarray:
        # BGR -> RGB, 0..1, normalize
        rgb = cv2.cvtColor(img_bgr[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return rgb

    def _binarize_mask(self, m: np.ndarray) -> np.ndarray:
        # Mass dataset stores building pixels in the R channel (BGR ch=2).
        # Take channel-wise max so the loader is robust to any encoding.
        if m.ndim == 3:
            m = m.max(axis=-1)
        return (m > 127).astype(np.uint8)

    def __getitem__(self, idx):
        pair_idx = idx % len(self.pairs)
        sat_path, map_path = self.pairs[pair_idx]
        sat = _read_tiff(sat_path)
        msk = _read_tiff(map_path)

        # Some Mass tiles contain large invalid (pure white / pure black) borders.
        # For training, try a few crops to land on a valid region.
        if self.split == "train" and self.crop_size:
            for _ in range(6):
                img_c, msk_c = self._random_crop(sat, msk)
                # invalid = pixel is exactly (255,255,255) or (0,0,0)
                rgb = img_c[..., :3]
                white = np.all(rgb == 255, axis=-1)
                black = np.all(rgb == 0, axis=-1)
                valid = 1.0 - (white | black).mean()
                if valid >= self.valid_pixel_thresh:
                    sat, msk = img_c, msk_c
                    break
            else:
                sat, msk = img_c, msk_c  # fallback to last try
            if self.augment:
                sat, msk = self._aug(sat, msk)
        elif self.crop_size and self.split != "test":
            # val: deterministic center crop for speed
            sat, msk = self._center_crop(sat, msk)

        img = self._normalize(sat)
        msk = self._binarize_mask(msk)
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
        msk_t = torch.from_numpy(msk).long().unsqueeze(0).float()  # (1,H,W)
        return img_t, msk_t

    # ---------- crops / augmentations ----------
    def _random_crop(self, img, msk):
        H, W = img.shape[:2]
        ch = cw = self.crop_size
        y = np.random.randint(0, H - ch + 1)
        x = np.random.randint(0, W - cw + 1)
        return img[y:y+ch, x:x+cw], msk[y:y+ch, x:x+cw]

    def _center_crop(self, img, msk):
        H, W = img.shape[:2]
        ch = cw = self.crop_size
        y = (H - ch) // 2; x = (W - cw) // 2
        return img[y:y+ch, x:x+cw], msk[y:y+ch, x:x+cw]

    def _aug(self, img, msk):
        if np.random.rand() < 0.5:
            img = img[:, ::-1].copy(); msk = msk[:, ::-1].copy()
        if np.random.rand() < 0.5:
            img = img[::-1, :].copy(); msk = msk[::-1, :].copy()
        k = np.random.randint(0, 4)
        if k:
            img = np.rot90(img, k).copy(); msk = np.rot90(msk, k).copy()
        # brightness jitter (small)
        if np.random.rand() < 0.5:
            f = 0.85 + 0.3 * np.random.rand()
            img = np.clip(img.astype(np.float32) * f, 0, 255).astype(img.dtype)
        return img, msk


def tile_inference(model, img_bgr, crop=320, stride=288, device="cuda"):
    """Tile-based inference for arbitrary-sized images. Returns prob map (H,W)."""
    H, W = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    prob = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    ys = list(range(0, max(1, H - crop), stride)) + [max(0, H - crop)]
    xs = list(range(0, max(1, W - crop), stride)) + [max(0, W - crop)]
    ys = sorted(set(ys)); xs = sorted(set(xs))
    model.eval()
    import torch
    with torch.no_grad():
        for y in ys:
            for x in xs:
                tile = rgb[y:y+crop, x:x+crop]
                th, tw = tile.shape[:2]
                if th != crop or tw != crop:
                    pad = np.zeros((crop, crop, 3), dtype=np.float32)
                    pad[:th, :tw] = tile; tile = pad
                t = torch.from_numpy(tile.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
                out = torch.sigmoid(model(t))[0, 0].cpu().numpy()
                prob[y:y+th, x:x+tw] += out[:th, :tw]
                cnt[y:y+th, x:x+tw] += 1
    prob = prob / np.maximum(cnt, 1e-6)
    return prob
