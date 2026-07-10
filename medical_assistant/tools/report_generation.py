"""
Chest X-ray report generation tool backed by the MedRAX baseline models.

Adapted from `tetci-report-generation.ipynb` (which mirrors MedRAX's
`report_generation.py`). Two VisionEncoderDecoder models turn a frontal chest
X-ray into the two narrative sections of a radiology report:

  * IAMJB/chexpert-mimic-cxr-findings-baseline    -> the "Findings" section
  * IAMJB/chexpert-mimic-cxr-impression-baseline  -> the "Impression" section

Each is a ViT image encoder + BERT text decoder; generation uses beam search
(width 2) with `decoder_start_token_id = tokenizer.cls_token_id`, exactly as the
notebook / MedRAX source do. The notebook runs both models over the
chest-agent-bench images and dumps `findings`/`impression` per image to a CSV.

Like `classification.py`, this tool is **cache-first**: it looks the image up in
that precomputed CSV and returns the stored report. Only on a cache miss does it
lazily load the two models and run live inference (mirroring the notebook). The
live path needs the HF model weights (downloaded on first use); when they are
unavailable it fails gracefully so the cached path keeps working on any machine.
"""

import os
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool


# The two MedRAX baseline checkpoints (overridable via env for offline mirrors).
FINDINGS_MODEL = os.environ.get(
    "REPORT_FINDINGS_MODEL", "IAMJB/chexpert-mimic-cxr-findings-baseline"
)
IMPRESSION_MODEL = os.environ.get(
    "REPORT_IMPRESSION_MODEL", "IAMJB/chexpert-mimic-cxr-impression-baseline"
)

# Max tokens generated per section (notebook default).
DEFAULT_MAX_LENGTH = 128

# Precomputed reports shipped with the ChexMM dataset (notebook output). Columns:
# image_name, image_path, full_path, findings, impression.
DEFAULT_CACHE_CSV = os.environ.get(
    "REPORT_PREDS_CSV",
    os.path.join("data", "ChexMM", "report_generation_predictions.csv"),
)


def _normalize(path: str) -> str:
    """Normalize a path for matching: forward slashes, no leading './'."""
    return str(path).replace("\\", "/").lstrip("./")


class _ReportCache:
    """Lazily-loaded lookup over the precomputed report-generation CSV.

    The CSV is keyed by a dataset-relative `image_path` such as
    `figures/11583/figure_1.jpg`, while callers pass a full path like
    `data/ChexMM/figures/11583/figure_1.jpg`. Bare filenames collide across case
    folders (`figure_1.jpg` recurs), so we match on the relative path: a suffix
    match against the full key, with a `<case>/<file>` index as a fallback.
    (Same matching strategy as `classification._PredictionCache`.)
    """

    def __init__(self, csv_path: str = DEFAULT_CACHE_CSV):
        self.csv_path = csv_path
        self._by_key: Optional[Dict[str, Dict[str, str]]] = None
        self._by_tail: Dict[str, str] = {}

    def _load(self) -> Dict[str, Dict[str, str]]:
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
                "findings": str(row.get("findings", "") or ""),
                "impression": str(row.get("impression", "") or ""),
            }
            # Index by the last two components (`<case>/<file>`) for a looser match.
            parts = key.split("/")
            if len(parts) >= 2:
                self._by_tail["/".join(parts[-2:])] = key
        return self._by_key

    def lookup(self, image_path: str) -> Optional[Dict[str, str]]:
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


class ReportGenerationInput(BaseModel):
    """Input schema for the chest X-ray report generation tool."""

    image_path: Union[str, List[str]] = Field(
        ...,
        description=(
            "REQUIRED. Path to the frontal chest X-ray image file (JPG or PNG), e.g. "
            "'data/ChexMM/figures/11583/figure_1.jpg'. This field is mandatory and "
            "must always be provided. May also be a list of image paths, in which "
            "case a report is generated for each image separately and the per-image "
            "results are returned."
        ),
    )


class ChestXrayReportGenerationTool:
    """
    Generates a structured radiology report (Findings + Impression) for a frontal
    chest X-ray using the MedRAX baseline VisionEncoderDecoder models.

    Cache-first: results are read from the precomputed report CSV when the image is
    present there. On a cache miss the two models are loaded once and cached on the
    instance, then used for live inference.
    """

    def __init__(self, cache_csv: str = DEFAULT_CACHE_CSV,
                 device: Optional[str] = None):
        self.cache = _ReportCache(cache_csv)
        # Allow forcing the compute device via REPORT_DEVICE; explicit arg wins.
        self.device = device or os.environ.get("REPORT_DEVICE") or None
        # Live-inference state (loaded lazily on the first cache miss). Each bundle
        # is a (model, tokenizer, processor) tuple, keyed by section.
        self._models: Optional[Dict[str, tuple]] = None

    # ── Live MedRAX inference (notebook parity) ───────────────────────────────
    def _load_models(self):
        """Lazily load the findings + impression model bundles (notebook
        `load_report_models`). Each bundle is loaded exactly as MedRAX does."""
        if self._models is not None:
            return

        import torch
        from transformers import (
            BertTokenizer,
            ViTImageProcessor,
            VisionEncoderDecoderModel,
        )

        # HF models may be gated/private mirrors; pass a token when available.
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        )
        auth_kwargs = {"token": hf_token} if hf_token else {}

        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        def load_bundle(model_id: str):
            print(f"[report_generation] Loading model: {model_id} ...")
            model = (
                VisionEncoderDecoderModel.from_pretrained(model_id, **auth_kwargs)
                .eval()
                .to(self.device)
            )
            tokenizer = BertTokenizer.from_pretrained(model_id, **auth_kwargs)
            processor = ViTImageProcessor.from_pretrained(model_id, **auth_kwargs)
            return model, tokenizer, processor

        self._models = {
            "findings": load_bundle(FINDINGS_MODEL),
            "impression": load_bundle(IMPRESSION_MODEL),
        }
        print(f"[report_generation] Models loaded on {self.device}.")

    def _preprocess_image(self, image_path: str, processor, model):
        """Preprocess + resize to the encoder's expected input size.

        MedRAX explicitly handles the case where the processor's output size does
        not match the encoder's configured `image_size`.
        """
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        pixel_values = processor(image, return_tensors="pt").pixel_values

        expected_size = model.config.encoder.image_size
        actual_size = pixel_values.shape[-1]
        if expected_size != actual_size:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values,
                size=(expected_size, expected_size),
                mode="bilinear",
                align_corners=False,
            )
        return pixel_values.to(self.device)

    def _generate_section(self, pixel_values, model, tokenizer,
                          max_length: int = DEFAULT_MAX_LENGTH) -> str:
        """Generate one report section with MedRAX-style beam search."""
        import torch
        from transformers import GenerationConfig

        generation_config = GenerationConfig(
            num_return_sequences=1,
            max_length=max_length,
            use_cache=True,
            num_beams=2,
            bos_token_id=model.config.bos_token_id,
            eos_token_id=model.config.eos_token_id,
            pad_token_id=model.config.pad_token_id,
            decoder_start_token_id=tokenizer.cls_token_id,
        )

        with torch.inference_mode():
            generated_ids = model.generate(
                pixel_values, generation_config=generation_config
            )
        return tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

    def _generate_live(self, image_path: str) -> Dict[str, str]:
        """Generate findings + impression for one image (notebook
        `generate_report`)."""
        self._load_models()
        f_model, f_tok, f_proc = self._models["findings"]
        i_model, i_tok, i_proc = self._models["impression"]

        f_pixels = self._preprocess_image(image_path, f_proc, f_model)
        i_pixels = self._preprocess_image(image_path, i_proc, i_model)

        findings = self._generate_section(f_pixels, f_model, f_tok)
        impression = self._generate_section(i_pixels, i_model, i_tok)
        return {"findings": findings, "impression": impression}

    # ── Tool entry point ──────────────────────────────────────────────────────
    def __call__(self, image_path: Union[str, List[str]]) -> dict:
        # Accept either a single path or a list of paths. A list is produced for
        # multi-subfigure items; generate a report for each image.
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
                return self._generate_one(paths[0])
            return {
                "image_paths": paths,
                "num_images": len(paths),
                "results": [self._generate_one(p) for p in paths],
                "model": "MedRAX (chexpert-mimic-cxr baselines)",
                "status": "output",
            }
        return self._generate_one(image_path)

    def _generate_one(self, image_path: str) -> dict:
        # 1. Cache-first lookup.
        report = self.cache.lookup(image_path)
        if report is not None:
            return {
                "image_path": image_path,
                "findings": report["findings"],
                "impression": report["impression"],
                "report": _format_report(report),
                "model": "MedRAX (chexpert-mimic-cxr baselines)",
                "source": "cache",
                "status": "output",
            }

        # 2. Live inference fallback.
        if not os.path.exists(image_path):
            return {
                "image_path": image_path,
                "error": f"Image not found and not in report cache: {image_path}",
                "source": "none",
                "status": "error",
            }
        try:
            report = self._generate_live(image_path)
        except Exception as e:
            return {
                "image_path": image_path,
                "error": (
                    f"Not in report cache and live report generation failed: {e}"
                ),
                "source": "none",
                "status": "error",
            }

        return {
            "image_path": image_path,
            "findings": report["findings"],
            "impression": report["impression"],
            "report": _format_report(report),
            "model": "MedRAX (chexpert-mimic-cxr baselines)",
            "source": "live",
            "status": "output",
        }


def _format_report(report: Dict[str, str]) -> str:
    """Render the two sections into a single human-readable report string."""
    findings = (report.get("findings") or "").strip()
    impression = (report.get("impression") or "").strip()
    return f"FINDINGS:\n{findings}\n\nIMPRESSION:\n{impression}".strip()


# Instantiate the tool (cache loads lazily on first invoke; models only on a miss).
chest_xray_report_generation_tool = ChestXrayReportGenerationTool()

# Wrap for LangChain compatibility.
chest_xray_report_generation_assistant = StructuredTool.from_function(
    func=chest_xray_report_generation_tool,
    name="chest_xray_report_generation",
    description=(
        "Generates a full structured radiology report for a frontal chest X-ray using "
        "the MedRAX baseline models. "
        "REQUIRED ARGUMENTS: 'image_path' (the path to the image, or a list of paths, "
        "e.g. 'data/ChexMM/figures/11583/figure_1.jpg'). You MUST always pass "
        "'image_path' — the tool cannot run without it. Returns "
        "the 'Findings' and 'Impression' sections plus a combined formatted report. "
        "USE THIS WHEN: you want a broad narrative overview of a single study before "
        "narrowing down, or for Diagnosis/Characterization questions that benefit from a "
        "radiologist-style summary. CAUTION: the report describes ONE image at a time — "
        "for multi-image or comparison questions, generate a report per image and pass "
        "the matching image_path; do not assume a report describes a figure you did not "
        "pass. If the report contradicts other tool evidence, trust the specialized "
        "tools (classification, grounding) over the narrative. Uses precomputed reports "
        "when available."
    ),
    args_schema=ReportGenerationInput,
)


# Example usage (uncomment to test in your environment):
# result = chest_xray_report_generation_assistant.invoke({
#     "image_path": "data/ChexMM/figures/11583/figure_1.jpg",
# })
# print(result)
