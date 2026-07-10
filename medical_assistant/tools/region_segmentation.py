"""
Chest X-ray anatomical region segmentation tool backed by the MedRAX PSPNet model.

Adapted from `tetci-region-segmentation.ipynb` (which mirrors MedRAX's
`segmentation.py`). It runs torchxrayvision's ChestX-Det PSPNet model to segment
a frontal chest X-ray into 14 anatomical structures (lungs, heart, clavicles,
scapulae, spine, mediastinum, ...), saves a colored overlay PNG, and computes
per-organ geometric/intensity metrics (area, centroid, bounding box, aspect
ratio, relative position, mean/std intensity, confidence).

Like `classification.py` and `report_generation.py`, this tool is **cache-first**:
it looks the image up in the precomputed segmentation CSV and returns the stored
organs + metrics + overlay path. Only on a cache miss does it lazily load the
PSPNet model and run live inference (mirroring the notebook). The live path needs
`torchxrayvision` + `scikit-image` + the PSPNet weights (downloaded on first use);
when they are unavailable it fails gracefully so the cached path keeps working on
any machine.
"""

import os
import json
from typing import Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool


# The 14 ChestX-Det structures and their PSPNet channel indices (matches MedRAX
# `segmentation.py` exactly).
ORGAN_MAP: Dict[str, int] = {
    "Left Clavicle": 0,
    "Right Clavicle": 1,
    "Left Scapula": 2,
    "Right Scapula": 3,
    "Left Lung": 4,
    "Right Lung": 5,
    "Left Hilus Pulmonis": 6,
    "Right Hilus Pulmonis": 7,
    "Heart": 8,
    "Aorta": 9,
    "Facies Diaphragmatica": 10,
    "Mediastinum": 11,
    "Weasand": 12,
    "Spine": 13,
}

# Assumed pixel spacing (mm); only accurate for DICOM inputs (notebook constant).
PIXEL_SPACING_MM = 0.2

# Probability above which a per-pixel organ prediction is kept (notebook).
MASK_THRESHOLD = 0.5

# Precomputed segmentation results shipped with the ChexMM dataset (notebook
# output). Columns: image_name, image_path, full_path, viz_path,
# segmented_organs, metrics_json, status.
DEFAULT_CACHE_CSV = os.environ.get(
    "SEGMENTATION_PREDS_CSV",
    os.path.join("data", "ChexMM", "segmentation_predictions.csv"),
)

# Where live-inference overlay PNGs are written.
DEFAULT_MASKS_DIR = os.environ.get(
    "SEGMENTATION_MASKS_DIR", os.path.join("results", "segmentation_masks")
)


def _normalize(path: str) -> str:
    """Normalize a path for matching: forward slashes, no leading './'."""
    return str(path).replace("\\", "/").lstrip("./")


def _parse_json(value, default):
    """Best-effort JSON decode of a CSV cell; return `default` on failure."""
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


class _SegmentationCache:
    """Lazily-loaded lookup over the precomputed segmentation CSV.

    Keyed by a dataset-relative `image_path` (e.g. `figures/11583/figure_1.jpg`);
    callers pass full paths. Uses the same exact -> suffix -> `<case>/<file>`
    matching as `classification._PredictionCache`.
    """

    def __init__(self, csv_path: str = DEFAULT_CACHE_CSV):
        self.csv_path = csv_path
        self._by_key: Optional[Dict[str, Dict]] = None
        self._by_tail: Dict[str, str] = {}

    def _load(self) -> Dict[str, Dict]:
        if self._by_key is not None:
            return self._by_key

        self._by_key = {}
        if not os.path.exists(self.csv_path):
            return self._by_key

        import pandas as pd

        df = pd.read_csv(self.csv_path)
        if "image_path" not in df.columns:
            return self._by_key
        for _, row in df.iterrows():
            key = _normalize(row["image_path"])
            self._by_key[key] = {
                "viz_path": str(row.get("viz_path", "") or ""),
                "segmented_organs": _parse_json(row.get("segmented_organs"), []),
                "metrics": _parse_json(row.get("metrics_json"), {}),
                "status": str(row.get("status", "") or ""),
            }
            parts = key.split("/")
            if len(parts) >= 2:
                self._by_tail["/".join(parts[-2:])] = key
        return self._by_key

    def lookup(self, image_path: str) -> Optional[Dict]:
        cache = self._load()
        if not cache:
            return None

        target = _normalize(image_path)

        if target in cache:
            return cache[target]

        for key in cache:
            if target == key or target.endswith("/" + key):
                return cache[key]

        tail = "/".join(target.split("/")[-2:])
        if tail in self._by_tail:
            return cache[self._by_tail[tail]]

        return None


class RegionSegmentationInput(BaseModel):
    """Input schema for the chest X-ray region segmentation tool."""

    image_path: Union[str, List[str]] = Field(
        ...,
        description=(
            "REQUIRED. Path to the frontal chest X-ray image file (JPG or PNG) to "
            "segment into anatomical structures, e.g. "
            "'data/ChexMM/figures/11583/figure_1.jpg'. This field is mandatory and "
            "must always be provided. May also be a list of image paths, in which "
            "case each image is segmented separately and the per-image results are "
            "returned."
        ),
    )


class ChestXrayRegionSegmentationTool:
    """
    Segments a frontal chest X-ray into 14 anatomical structures using MedRAX's
    torchxrayvision PSPNet model.

    Cache-first: results are read from the precomputed segmentation CSV when the
    image is present there. On a cache miss the PSPNet model is loaded once and
    cached on the instance, then used for live inference (saving a fresh overlay
    PNG under `masks_dir`).
    """

    def __init__(self, cache_csv: str = DEFAULT_CACHE_CSV,
                 masks_dir: str = DEFAULT_MASKS_DIR,
                 device: Optional[str] = None):
        self.cache = _SegmentationCache(cache_csv)
        self.masks_dir = masks_dir
        # Allow forcing the compute device via SEGMENTATION_DEVICE; arg wins.
        self.device = device or os.environ.get("SEGMENTATION_DEVICE") or None
        # Live-inference state (loaded lazily on the first cache miss).
        self._model = None
        self._transform = None

    # ── Live MedRAX inference (notebook parity) ───────────────────────────────
    def _load_model(self):
        """Lazily load the PSPNet model + preprocessing transform (notebook
        `load_model`)."""
        if self._model is not None:
            return

        import torch
        import torchvision
        import torchxrayvision as xrv

        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        print("[region_segmentation] Loading PSPNet segmentation model ...")
        model = xrv.baseline_models.chestx_det.PSPNet().to(self.device)
        model.eval()
        transform = torchvision.transforms.Compose([
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(512),
        ])
        self._model = model
        self._transform = transform
        print(f"[region_segmentation] Model loaded on {self.device}.")

    @staticmethod
    def _align_mask_to_original(mask, original_shape: Tuple[int, int]):
        """Reverse center-crop + resize to map a 512×512 mask back to original
        dims (notebook `align_mask_to_original`)."""
        import numpy as np
        import skimage.transform

        orig_h, orig_w = original_shape
        crop_size = min(orig_h, orig_w)
        crop_top = (orig_h - crop_size) // 2
        crop_left = (orig_w - crop_size) // 2

        resized_mask = skimage.transform.resize(
            mask, (crop_size, crop_size),
            order=0, preserve_range=True, anti_aliasing=False,
        )
        full_mask = np.zeros(original_shape)
        full_mask[crop_top:crop_top + crop_size,
                  crop_left:crop_left + crop_size] = resized_mask
        return full_mask

    def _compute_organ_metrics(self, mask, original_img, confidence: float) -> Optional[dict]:
        """Per-organ geometric/intensity metrics (notebook
        `compute_organ_metrics`)."""
        import numpy as np
        import skimage.measure

        if mask.shape != original_img.shape:
            mask = self._align_mask_to_original(mask, original_img.shape)

        props = skimage.measure.regionprops(mask.astype(int))
        if not props:
            return None

        p = props[0]
        area_cm2 = mask.sum() * (PIXEL_SPACING_MM / 10) ** 2
        ih, iw = mask.shape
        cy, cx = p.centroid

        organ_pixels = original_img[mask > 0]
        mean_int = float(organ_pixels.mean()) if len(organ_pixels) > 0 else 0.0
        std_int = float(organ_pixels.std()) if len(organ_pixels) > 0 else 0.0

        return {
            "area_pixels": int(mask.sum()),
            "area_cm2": float(area_cm2),
            "centroid": [float(cy), float(cx)],
            "bbox": list(map(int, p.bbox)),
            "width": int(p.bbox[3] - p.bbox[1]),
            "height": int(p.bbox[2] - p.bbox[0]),
            "aspect_ratio": float((p.bbox[2] - p.bbox[0]) / max(1, p.bbox[3] - p.bbox[1])),
            "relative_position": {
                "top": cy / ih,
                "left": cx / iw,
                "center_dist": float(np.sqrt(((cy / ih - 0.5) ** 2 + (cx / iw - 0.5) ** 2))),
            },
            "mean_intensity": mean_int,
            "std_intensity": std_int,
            "confidence_score": float(confidence),
        }

    def _save_visualization(self, original_img, pred_masks, organ_indices: List[int],
                            save_path: str) -> str:
        """Save a colored organ-overlay PNG (notebook `save_visualization`)."""
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")  # headless: no display needed
        import matplotlib.pyplot as plt

        inv_map = {v: k for k, v in ORGAN_MAP.items()}

        plt.figure(figsize=(10, 10))
        plt.imshow(original_img, cmap="gray",
                   extent=[0, original_img.shape[1], original_img.shape[0], 0])
        colors = plt.cm.rainbow(np.linspace(0, 1, len(organ_indices)))

        for organ_idx, color in zip(organ_indices, colors):
            mask = pred_masks[0, organ_idx].cpu().numpy()
            if mask.sum() > 0:
                if mask.shape != original_img.shape:
                    mask = self._align_mask_to_original(mask, original_img.shape)
                colored_mask = np.zeros((*original_img.shape, 4))
                colored_mask[mask > 0] = (*color[:3], 0.3)
                plt.imshow(colored_mask,
                           extent=[0, original_img.shape[1], original_img.shape[0], 0])
                plt.plot([], [], color=color, label=inv_map[organ_idx], linewidth=3)

        plt.title("Segmentation Overlay")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.axis("off")
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        return save_path

    def _segment_live(self, image_path: str) -> dict:
        """Run a single-image PSPNet forward pass + metrics + overlay (notebook
        `segment_image`)."""
        import torch
        import skimage.io
        import torchxrayvision as xrv
        from pathlib import Path

        self._load_model()
        os.makedirs(self.masks_dir, exist_ok=True)

        original_img = skimage.io.imread(image_path)
        if len(original_img.shape) > 2:
            original_img = original_img[:, :, 0]

        img = xrv.datasets.normalize(original_img, 255)
        img = img[None, ...]
        img = self._transform(img)
        img = torch.from_numpy(img).to(self.device)

        with torch.no_grad():
            pred = self._model(img)
            pred_probs = torch.sigmoid(pred)
            pred_masks = (pred_probs > MASK_THRESHOLD).float()

        all_indices = list(ORGAN_MAP.values())

        stem = Path(image_path).stem
        viz_path = os.path.join(self.masks_dir, f"{stem}_seg.png")
        self._save_visualization(original_img, pred_masks, all_indices, viz_path)

        metrics = {}
        for organ_name, organ_idx in ORGAN_MAP.items():
            mask = pred_masks[0, organ_idx].cpu().numpy()
            if mask.sum() > 0:
                m = self._compute_organ_metrics(
                    mask, original_img,
                    float(pred_probs[0, organ_idx].mean().cpu()),
                )
                if m:
                    metrics[organ_name] = m

        return {
            "viz_path": viz_path,
            "segmented_organs": list(metrics.keys()),
            "metrics": metrics,
            "status": "completed",
        }

    # ── Tool entry point ──────────────────────────────────────────────────────
    def __call__(self, image_path: Union[str, List[str]]) -> dict:
        # Accept either a single path or a list of paths. A list is produced for
        # multi-subfigure items; segment each image and return per-image results.
        if isinstance(image_path, (list, tuple)):
            paths = [p for p in image_path if p]
            if not paths:
                return {
                    "image_path": image_path,
                    "error": "No image paths provided.",
                    "source": "none",
                    "status": "error",
                }
            if len(paths) == 1:
                return self._segment_one(paths[0])
            return {
                "image_paths": paths,
                "num_images": len(paths),
                "results": [self._segment_one(p) for p in paths],
                "model": "MedRAX PSPNet (torchxrayvision ChestX-Det)",
                "status": "output",
            }
        return self._segment_one(image_path)

    def _segment_one(self, image_path: str) -> dict:
        # 1. Cache-first lookup.
        cached = self.cache.lookup(image_path)
        if cached is not None:
            return {
                "image_path": image_path,
                "viz_path": cached["viz_path"],
                "segmented_organs": cached["segmented_organs"],
                "metrics": cached["metrics"],
                "model": "MedRAX PSPNet (torchxrayvision ChestX-Det)",
                "source": "cache",
                "status": "output",
            }

        # 2. Live inference fallback.
        if not os.path.exists(image_path):
            return {
                "image_path": image_path,
                "error": f"Image not found and not in segmentation cache: {image_path}",
                "source": "none",
                "status": "error",
            }
        try:
            result = self._segment_live(image_path)
        except Exception as e:
            return {
                "image_path": image_path,
                "error": (
                    f"Not in segmentation cache and live segmentation failed: {e}"
                ),
                "source": "none",
                "status": "error",
            }

        return {
            "image_path": image_path,
            "viz_path": result["viz_path"],
            "segmented_organs": result["segmented_organs"],
            "metrics": result["metrics"],
            "model": "MedRAX PSPNet (torchxrayvision ChestX-Det)",
            "source": "live",
            "status": "output",
        }


# Instantiate the tool (cache loads lazily on first invoke; model only on a miss).
chest_xray_region_segmentation_tool = ChestXrayRegionSegmentationTool()

# Wrap for LangChain compatibility.
chest_xray_region_segmentation_assistant = StructuredTool.from_function(
    func=chest_xray_region_segmentation_tool,
    name="chest_xray_region_segmentation",
    description=(
        "Segments a frontal chest X-ray into 14 anatomical structures (lungs, heart, "
        "clavicles, scapulae, spine, mediastinum, aorta, hila, diaphragm, esophagus) "
        "using the MedRAX PSPNet model. "
        "REQUIRED ARGUMENTS: 'image_path' (the path to the image, e.g. "
        "'data/ChexMM/figures/11583/figure_1.jpg'). You MUST always pass 'image_path' — "
        "the tool cannot run without it. Returns the list of "
        "segmented organs and per-organ metrics (area, centroid, bounding box, aspect "
        "ratio, relative position, intensity, confidence), plus a colored overlay "
        "visualization. "
        "USE THIS WHEN: you need to establish or confirm anatomy and spatial reference "
        "frames — which side/lobe a region belongs to, relative organ sizes (e.g. "
        "cardiac silhouette for cardiomegaly), or whether a structure is shifted, "
        "enlarged, or displaced (Localization, Relationship, Comparison questions). "
        "Combine with xray_phrase_grounding to map a finding's box onto a named organ. "
        "Uses precomputed segmentations when available."
    ),
    args_schema=RegionSegmentationInput,
)


# Example usage (uncomment to test in your environment):
# result = chest_xray_region_segmentation_assistant.invoke({
#     "image_path": "data/ChexMM/figures/11583/figure_1.jpg",
# })
# print(result)
