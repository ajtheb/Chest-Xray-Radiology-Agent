"""
Chest X-ray phrase grounding tool backed by Microsoft's MAIRA-2 model.

Adapted from MedRAX's grounding tool
(https://github.com/bowang-lab/MedRAX/blob/main/medrax/tools/grounding.py),
restructured to match this repo's `StructuredTool` conventions (see
`vqa_medgemma.py`): the model loads lazily on first invoke, authenticates with an
HF token for the gated repo, and falls back gracefully when `accelerate`/CUDA are
unavailable (e.g. CPU / Apple Silicon).

Given a frontal chest X-ray and a medical phrase (e.g. "Pleural effusion"), MAIRA-2
locates the finding and returns normalized bounding boxes plus a saved visualization
of the boxes drawn on the image.
"""

import os
import uuid
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Union

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool


# Default MAIRA-2 checkpoint (matches the MedRAX reference).
DEFAULT_MODEL_NAME = os.environ.get("MAIRA2_MODEL", "microsoft/maira-2")


class XRayPhraseGroundingInput(BaseModel):
    """Input schema for the MAIRA-2 phrase grounding tool. JPG or PNG images only."""

    image_path: Union[str, List[str]] = Field(
        ...,
        description=(
            "REQUIRED. Path to the frontal chest X-ray image file (JPG or PNG), e.g. "
            "'data/ChexMM/figures/11583/figure_1.jpg'. This field is mandatory and "
            "must always be provided. May also be a list of image paths, in which "
            "case the phrase is grounded in each image separately and the per-image "
            "results are returned."
        ),
    )
    phrase: str = Field(
        ...,
        description=(
            "REQUIRED. Medical finding or condition to locate in the image "
            "(e.g., 'Pleural effusion', 'Cardiomegaly'). This field is mandatory and "
            "must always be provided."
        ),
    )
    max_new_tokens: int = Field(
        300, description="Maximum number of new tokens to generate."
    )


class XRayPhraseGroundingTool:
    """
    Grounds (localizes) medical findings in chest X-ray images using MAIRA-2.

    Returns bounding box coordinates in [x_topleft, y_topleft, x_bottomright,
    y_bottomright] format — model coordinates are relative (0-1), image coordinates
    are in pixels — along with a saved visualization. The model and processor are
    loaded once on first use and cached on the instance.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME,
                 device: Optional[str] = None, temp_dir: Optional[str] = None,
                 quant: Optional[str] = None):
        self.model_name = model_name
        # Compute device: arg > MAIRA2_DEVICE env > None (auto-resolve at load).
        # Set MAIRA2_DEVICE to a specific GPU (e.g. "cuda:1") to pin this model to
        # a card separate from MedGemma on a multi-GPU box (e.g. Kaggle T4 x2).
        self.device = device or os.environ.get("MAIRA2_DEVICE") or None
        # Quantization: arg > MAIRA2_QUANT env > "auto" (4-bit on CUDA, else bf16).
        # One of: auto | 4bit | 8bit | none. See tools/quant.py.
        self.quant = quant or os.environ.get("MAIRA2_QUANT") or "auto"
        self.model = None
        self.processor = None
        self.temp_dir = Path(temp_dir) if temp_dir else Path(tempfile.mkdtemp())
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _load_model(self):
        """Lazily load MAIRA-2 + its processor (mirrors MedRAX `__init__`)."""
        if self.model is not None and self.processor is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        # MAIRA-2 is a gated repo: authenticate with an HF token if provided.
        # Set HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) in your environment / .env, and
        # request access at https://huggingface.co/microsoft/maira-2.
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        )
        auth_kwargs = {"token": hf_token} if hf_token else {}

        # Resolve device: CUDA > MPS (Apple Silicon) > CPU.
        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        # `device_map` needs `accelerate`; only use it when available.
        try:
            import accelerate  # noqa: F401
            has_accelerate = True
        except ImportError:
            has_accelerate = False

        model_kwargs = dict(auth_kwargs)
        model_kwargs["trust_remote_code"] = True
        if has_accelerate:
            model_kwargs["device_map"] = self.device

        # Resolve the requested quantization into model kwargs (auto|4bit|8bit|none).
        from .quant import resolve_quant
        qk = resolve_quant(self.quant, torch, log_prefix="[grounding] ")
        qk.pop("quantized")
        model_kwargs.update(qk)

        print(f"[grounding] Loading model: {self.model_name} ...")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, trust_remote_code=True, **auth_kwargs
        )

        # Without device_map, the model loads on CPU — move it ourselves.
        if not has_accelerate and "quantization_config" not in model_kwargs:
            self.model = self.model.to(self.device)

        self.model = self.model.eval()
        print(f"[grounding] Model loaded on {self.device}.")

    def _visualize_bboxes(self, image, bboxes: List[Tuple[float, float, float, float]],
                          phrase: str) -> str:
        """Draw bounding boxes on the image and save the visualization."""
        import matplotlib
        matplotlib.use("Agg")  # headless backend
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 12))
        plt.imshow(image, cmap="gray")

        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            plt.gca().add_patch(
                plt.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    color="red",
                    linewidth=2,
                )
            )

        plt.title(f"Located: {phrase}", pad=20)
        plt.axis("off")

        viz_path = self.temp_dir / f"grounding_{uuid.uuid4().hex[:8]}.png"
        plt.savefig(viz_path, bbox_inches="tight", dpi=150)
        plt.close()
        return str(viz_path)

    def __call__(self, image_path: Union[str, List[str]], phrase: str,
                 max_new_tokens: int = 300) -> dict:
        # Accept either a single path or a list of paths. A list is produced for
        # multi-subfigure items; ground the phrase in each image and return
        # per-image results.
        if isinstance(image_path, (list, tuple)):
            paths = [p for p in image_path if p]
            if not paths:
                return {
                    "image_path": image_path,
                    "phrase": phrase,
                    "error": "No image paths provided.",
                    "analysis_status": "failed",
                }
            if len(paths) == 1:
                return self._ground_one(paths[0], phrase, max_new_tokens)
            return {
                "image_paths": paths,
                "num_images": len(paths),
                "phrase": phrase,
                "results": [
                    self._ground_one(p, phrase, max_new_tokens) for p in paths
                ],
                "analysis_status": "completed",
            }
        return self._ground_one(image_path, phrase, max_new_tokens)

    def _ground_one(self, image_path: str, phrase: str,
                    max_new_tokens: int = 300) -> dict:
        from PIL import Image
        import torch

        try:
            self._load_model()
        except Exception as e:
            msg = str(e)
            if "gated" in msg.lower() or "401" in msg or "restricted" in msg.lower():
                msg += (
                    " MAIRA-2 is a gated model: request access at "
                    "https://huggingface.co/microsoft/maira-2 and set HF_TOKEN "
                    "in your environment (or .env)."
                )
            return {
                "image_path": image_path,
                "phrase": phrase,
                "error": f"Failed to load MAIRA-2 model: {msg}",
                "analysis_status": "failed",
            }

        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            image = Image.open(image_path)
            if image.mode != "RGB":
                image = image.convert("RGB")

            inputs = self.processor.format_and_preprocess_phrase_grounding_input(
                frontal_image=image, phrase=phrase, return_tensors="pt"
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                )

            prompt_length = inputs["input_ids"].shape[-1]
            decoded_text = self.processor.decode(
                output[0][prompt_length:], skip_special_tokens=True
            )
            predictions = self.processor.convert_output_to_plaintext_or_grounded_sequence(
                decoded_text
            )

            metadata = {
                "image_path": image_path,
                "original_size": image.size,
                "model_input_size": tuple(inputs["pixel_values"].shape[-2:]),
                "device": str(self.model.device),
            }

            if not predictions:
                return {
                    "image_path": image_path,
                    "phrase": phrase,
                    "predictions": [],
                    "visualization_path": None,
                    "metadata": metadata,
                    "analysis_status": "completed_no_finding",
                }

            # Process each (phrase, bboxes) prediction.
            processed_predictions = []
            for pred_phrase, pred_bboxes in predictions:
                if not pred_bboxes:
                    continue
                model_bboxes = [list(bbox) for bbox in pred_bboxes]
                image_bboxes = [
                    self.processor.adjust_box_for_original_image_size(
                        bbox, width=image.size[0], height=image.size[1]
                    )
                    for bbox in model_bboxes
                ]
                processed_predictions.append({
                    "phrase": pred_phrase,
                    "bounding_boxes": {
                        "model_coordinates": model_bboxes,
                        "image_coordinates": image_bboxes,
                    },
                })

            if not processed_predictions:
                return {
                    "image_path": image_path,
                    "phrase": phrase,
                    "predictions": [],
                    "visualization_path": None,
                    "metadata": metadata,
                    "analysis_status": "completed_no_finding",
                }

            # Visualize all boxes (in original-image pixel coordinates).
            all_bboxes = []
            for pred in processed_predictions:
                all_bboxes.extend(pred["bounding_boxes"]["image_coordinates"])
            viz_path = self._visualize_bboxes(image, all_bboxes, phrase)

            return {
                "image_path": image_path,
                "phrase": phrase,
                "predictions": processed_predictions,
                "visualization_path": viz_path,
                "metadata": metadata,
                "analysis_status": "completed",
            }

        except Exception as e:
            return {
                "image_path": image_path,
                "phrase": phrase,
                "error": str(e),
                "analysis_status": "failed",
            }


# Instantiate the tool (model loads lazily on first invoke).
xray_phrase_grounding_tool = XRayPhraseGroundingTool()

# Wrap for LangChain compatibility.
xray_phrase_grounding_assistant = StructuredTool.from_function(
    func=xray_phrase_grounding_tool,
    name="xray_phrase_grounding",
    description=(
        "Locates a specific medical finding in a frontal chest X-ray and returns where "
        "it is, using the MAIRA-2 model. "
        "REQUIRED ARGUMENTS: 'image_path' (the path to the image, e.g. "
        "'data/ChexMM/figures/11583/figure_1.jpg') and 'phrase' (the finding to locate, "
        "e.g. 'Pleural effusion', 'Cardiomegaly'). You MUST always pass BOTH — the tool "
        "cannot run without them. Returns bounding box "
        "coordinates ([x_topleft, y_topleft, x_bottomright, y_bottomright], model coords "
        "relative 0-1 and image coords in pixels), a saved visualization path, and "
        "metadata. "
        "USE THIS WHEN: the question or answer options hinge on WHERE a finding is — "
        "laterality (left vs right lung), region (upper/middle/lower lobe, peripheral "
        "vs central), or which side a finding predominates (Localization, Detection, "
        "Relationship questions). Use the returned coordinates to verify spatial claims "
        "instead of guessing; the box's x-position tells you left vs right and its "
        "y-position tells you upper vs lower."
    ),
    args_schema=XRayPhraseGroundingInput,
)


# Example usage (uncomment to test in your environment):
# result = xray_phrase_grounding_assistant.invoke({
#     "image_path": "assets/Atelectasis.jpg",
#     "phrase": "Atelectasis",
#     "max_new_tokens": 300,
# })
# print(result)
