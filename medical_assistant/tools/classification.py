"""
Multi-label chest X-ray classification tool backed by UniChest.

Adapted from `tetci-unichest-classification.ipynb`. UniChest
(https://github.com/Elfenreigen/UniChest) is a CLIP-style model that scores a
frontal chest X-ray against 28 thoracic findings (a ResNet image encoder + a
clinical-BERT text encoder fused by a TQN query module). The notebook runs the
model over the chest-agent-bench dataset and dumps the per-image probabilities to
`chest-agent-bench-preds.csv`.

To stay fast and reproducible, this tool is **cache-first**: it looks the image up
in that precomputed CSV and returns the stored probabilities. Only on a cache miss
does it lazily load the UniChest model and run live inference (mirroring the
notebook). The live path needs the cloned UniChest repo + pretrained weights, set
via the `UNICHEST_*` environment variables; when those are unavailable it fails
gracefully so the cached path remains usable on any machine.
"""

import os
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool


# The 28 findings UniChest scores, in the column order used by the notebook and the
# cached CSV (`text_list` in the notebook).
LABELS: List[str] = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Clavicle fracture", "Consolidation", "Emphysema", "Enlarged PA", "ILD",
    "Infiltration", "Lung Opacity", "Edema", "Lung cavity", "Lung cyst",
    "Mediastinal shift", "Nodule/Mass", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis", "Rib fracture", "Other lesion", "COPD",
    "Lung tumor", "Pneumonia", "Tuberculosis", "Other disease", "No finding",
]

# Probability above which a finding is reported as positive.
DEFAULT_THRESHOLD = 0.5

# Precomputed predictions shipped with the ChexMM dataset (notebook output).
DEFAULT_CACHE_CSV = os.environ.get(
    "UNICHEST_PREDS_CSV",
    os.path.join("data", "ChexMM", "chest-agent-bench-preds.csv"),
)


def _normalize(path: str) -> str:
    """Normalize a path for matching: forward slashes, no leading './'."""
    return str(path).replace("\\", "/").lstrip("./")


class _PredictionCache:
    """Lazily-loaded lookup over the precomputed UniChest predictions CSV.

    The CSV is keyed by a dataset-relative `image_path` such as
    `figures/11583/figure_1.jpg`, while callers pass a full path like
    `data/ChexMM/figures/11583/figure_1.jpg`. Bare filenames collide across case
    folders (`figure_1.jpg` recurs), so we match on the relative path: a suffix
    match against the full key, with a `<case>/<file>` index as a fallback.
    """

    def __init__(self, csv_path: str = DEFAULT_CACHE_CSV):
        self.csv_path = csv_path
        self._by_key: Optional[Dict[str, Dict[str, float]]] = None
        self._by_tail: Dict[str, str] = {}

    def _load(self) -> Dict[str, Dict[str, float]]:
        if self._by_key is not None:
            return self._by_key

        self._by_key = {}
        if not os.path.exists(self.csv_path):
            return self._by_key

        import pandas as pd

        df = pd.read_csv(self.csv_path)
        label_cols = [c for c in LABELS if c in df.columns]
        for _, row in df.iterrows():
            key = _normalize(row["image_path"])
            self._by_key[key] = {c: float(row[c]) for c in label_cols}
            # Index by the last two components (`<case>/<file>`) for a looser match.
            parts = key.split("/")
            if len(parts) >= 2:
                self._by_tail["/".join(parts[-2:])] = key
        return self._by_key

    def lookup(self, image_path: str) -> Optional[Dict[str, float]]:
        cache = self._load()
        if not cache:
            return None

        target = _normalize(image_path)

        # Exact match first.
        if target in cache:
            return cache[target]

        # Suffix match: the cached relative key is a tail of the full input path.
        for key in cache:
            if target == key or target.endswith("/" + key):
                return cache[key]

        # Fallback: match on `<case>/<file>`.
        tail = "/".join(target.split("/")[-2:])
        if tail in self._by_tail:
            return cache[self._by_tail[tail]]

        return None


def _summarize(probs: Dict[str, float], threshold: float) -> dict:
    """Turn a label->probability map into a structured, ranked summary."""
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    positive = [
        {"finding": label, "probability": round(p, 4)}
        for label, p in ranked
        if p >= threshold
    ]
    return {
        "probabilities": {label: round(p, 4) for label, p in probs.items()},
        "positive_findings": positive,
        "top_finding": ranked[0][0] if ranked else None,
        "threshold": threshold,
    }


class ClassificationInput(BaseModel):
    """Input schema for the UniChest chest X-ray classification tool."""

    image_path: Union[str, List[str]] = Field(
        ...,
        description=(
            "REQUIRED. Path to the frontal chest X-ray image file (JPG or PNG), e.g. "
            "'data/ChexMM/figures/11583/figure_1.jpg'. This field is mandatory and "
            "must always be provided. May also be a list of image paths, in which "
            "case each image is classified separately and the per-image results are "
            "returned."
        ),
    )
    threshold: float = Field(
        DEFAULT_THRESHOLD,
        description=(
            "Probability threshold (0-1) above which a finding is reported as "
            "positive. Defaults to 0.5."
        ),
    )


class ChestXrayClassificationTool:
    """
    Classifies a frontal chest X-ray against 28 thoracic findings with UniChest.

    Cache-first: results are read from the precomputed predictions CSV when the
    image is present there. On a cache miss the UniChest model is loaded once and
    cached on the instance, then used for live inference.
    """

    def __init__(self, cache_csv: str = DEFAULT_CACHE_CSV,
                 device: Optional[str] = None):
        self.cache = _PredictionCache(cache_csv)
        self.device = device
        # Live-inference state (loaded lazily on the first cache miss).
        self._model = None
        self._image_encoder = None
        self._text_features = None
        self._image_res = 512

    # ── Live UniChest inference (notebook parity) ─────────────────────────────
    def _load_model(self):
        """Lazily build the UniChest model from the cloned repo + weights.

        Mirrors the notebook's `get_model`/`get_text_features`. Paths come from
        the environment so the cached path keeps working without them:
          * UNICHEST_REPO          -> path to a clone of Elfenreigen/UniChest
          * UNICHEST_CHECKPOINT    -> UniChest `checkpoint.pt`
          * UNICHEST_BERT_PRETRAINED -> Knowledge_Encoder `epoch_latest.pt`
          * UNICHEST_CONFIG        -> config yaml (defaults to repo `config/config.yaml`)
        """
        if self._model is not None:
            return

        import sys
        import yaml
        import torch

        repo = os.environ.get("UNICHEST_REPO")
        checkpoint = os.environ.get("UNICHEST_CHECKPOINT")
        bert_pretrained = os.environ.get("UNICHEST_BERT_PRETRAINED")
        if not (repo and checkpoint):
            raise RuntimeError(
                "Live UniChest inference needs UNICHEST_REPO (clone of "
                "github.com/Elfenreigen/UniChest) and UNICHEST_CHECKPOINT to be "
                "set. Otherwise only cached predictions are available."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)

        from transformers import AutoTokenizer
        from models.clip_tqn import CLP_clinical, ModelRes, TQN_Model_Add

        config_path = os.environ.get(
            "UNICHEST_CONFIG", os.path.join(repo, "config", "config.yaml")
        )
        config = yaml.load(open(config_path, "r"), Loader=yaml.Loader)
        config.update({
            "add_dataset": True, "max_length": 256, "bce": False, "asl": True,
            "class_num": 1, "gate_num": 3, "high_dim": 32, "freeze_bert": False,
            "finetune": True, "bert_model_name": "GanjinZero/UMLSBert_ENG",
        })
        self._image_res = int(config.get("image_res", 512))

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(self.device)

        image_encoder = ModelRes(res_base_model="resnet50").to(device)
        tokenizer = AutoTokenizer.from_pretrained(
            config["bert_model_name"], do_lower_case=True
        )
        text_encoder = CLP_clinical(bert_model_name=config["bert_model_name"]).to(device)

        if bert_pretrained and os.path.exists(bert_pretrained):
            ke = torch.load(bert_pretrained, map_location="cpu")
            text_encoder.load_state_dict(ke["state_dict"], strict=False)

        model = TQN_Model_Add(
            class_num=config["class_num"], gate_num=config["gate_num"],
            high_dim=config["high_dim"],
        ).to(device)

        ckpt = torch.load(checkpoint, map_location="cpu")
        image_encoder.load_state_dict(ckpt["image_encoder"])
        text_encoder.load_state_dict(ckpt["text_encoder"], strict=False)
        model.load_state_dict(ckpt["model"])

        model.eval()
        image_encoder.eval()
        text_encoder.eval()

        # Encode the fixed label set once (notebook `get_text_features`).
        text_token = tokenizer(
            LABELS, add_special_tokens=True, max_length=config["max_length"],
            pad_to_max_length=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            self._text_features = text_encoder.encode_text(text_token)

        self._model = model
        self._image_encoder = image_encoder

    def _predict_live(self, image_path: str) -> Dict[str, float]:
        """Run a single-image UniChest forward pass (notebook eval loop)."""
        import torch
        from PIL import Image
        from torchvision import transforms

        self._load_model()
        device = torch.device(self.device)

        normalize = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        transform = transforms.Compose([
            transforms.Resize([self._image_res, self._image_res],
                              interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            normalize,
        ])
        img = Image.open(image_path).convert("RGB")
        image = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features, _ = self._image_encoder(image)
            # `add_dataset` path: TQN returns (B, n_class, gate); take channel 0.
            pred_class, _ = self._model(image_features, self._text_features, None)
            probs = pred_class[:, :, 0].squeeze(0).cpu().numpy()

        return {label: float(p) for label, p in zip(LABELS, probs)}

    # ── Tool entry point ──────────────────────────────────────────────────────
    def __call__(self, image_path: Union[str, List[str]],
                 threshold: float = DEFAULT_THRESHOLD) -> dict:
        # Accept either a single path or a list of paths. A list is produced for
        # multi-subfigure items; classify each image and return per-image results.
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
                return self._classify_one(paths[0], threshold)
            return {
                "image_paths": paths,
                "num_images": len(paths),
                "results": [self._classify_one(p, threshold) for p in paths],
                "model": "UniChest",
                "status": "output",
            }
        return self._classify_one(image_path, threshold)

    def _classify_one(self, image_path: str, threshold: float = DEFAULT_THRESHOLD) -> dict:
        # 1. Cache-first lookup.
        probs = self.cache.lookup(image_path)
        if probs is not None:
            result = _summarize(probs, threshold)
            result.update({
                "image_path": image_path,
                "model": "UniChest",
                "source": "cache",
                "status": "output",
            })
            return result

        # 2. Live inference fallback.
        if not os.path.exists(image_path):
            return {
                "image_path": image_path,
                "error": f"Image not found and not in prediction cache: {image_path}",
                "source": "none",
                "status": "error",
            }
        try:
            probs = self._predict_live(image_path)
        except Exception as e:
            return {
                "image_path": image_path,
                "error": (
                    f"Not in prediction cache and live UniChest inference failed: {e}"
                ),
                "source": "none",
                "status": "error",
            }

        result = _summarize(probs, threshold)
        result.update({
            "image_path": image_path,
            "model": "UniChest",
            "source": "live",
            "status": "output",
        })
        return result


# Instantiate the tool (cache loads lazily on first invoke; model only on a miss).
chest_xray_classification_tool = ChestXrayClassificationTool()

# Wrap for LangChain compatibility.
chest_xray_classification_assistant = StructuredTool.from_function(
    func=chest_xray_classification_tool,
    name="chest_xray_classification",
    description=(
        "Detects and classifies thoracic findings in a frontal chest X-ray against 28 "
        "labels (e.g. Cardiomegaly, Pleural effusion, Pneumothorax, Nodule/Mass, "
        "Consolidation, Edema, Atelectasis, No finding) using the UniChest model. "
        "REQUIRED ARGUMENTS: 'image_path' (the path to the image, e.g. "
        "'data/ChexMM/figures/11583/figure_1.jpg'). You MUST always pass 'image_path' — "
        "the tool cannot run without it. OPTIONAL: 'threshold' (probability cutoff, "
        "default 0.5). Returns calibrated per-finding probabilities, the findings above "
        "threshold ranked by confidence, and the single most likely finding. "
        "USE THIS WHEN: the question asks what abnormality/disease is present, whether a "
        "specific finding exists, or to characterize/grade findings (Detection, "
        "Classification, Characterization, Diagnosis questions). Call this to get "
        "evidence-based labels before committing to an answer, instead of guessing from "
        "a visual impression. Uses precomputed predictions when available."
    ),
    args_schema=ClassificationInput,
)


# Example usage (uncomment to test in your environment):
# result = chest_xray_classification_assistant.invoke({
#     "image_path": "data/ChexMM/figures/11583/figure_1.jpg",
# })
# print(result)
