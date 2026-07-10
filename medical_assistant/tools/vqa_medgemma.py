"""
Visual Question Answering (VQA) tool backed by Google's MedGemma model.

Adapted from `evaluate-chest-mm-bench-medgemma-1-5-4b.ipynb`. The model is loaded
lazily (and only once) the first time the tool is invoked, so importing this module
stays cheap. Inference follows the MedGemma chat-template flow used in the notebook:
images + question are packed into a multimodal `messages` payload, run through
`AutoProcessor.apply_chat_template`, and decoded back to text.

Two answering modes are supported:
  * "free"          -> free-form descriptive answer (default).
  * "multiple_choice" -> constrained to a single A-F letter (notebook benchmark mode),
                         with the extracted letter returned alongside the raw response.
"""

import os
import re
from typing import List, Optional, Union

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool


# Default MedGemma checkpoint (matches the reference notebook).
DEFAULT_MODEL_NAME = os.environ.get("MEDGEMMA_MODEL", "google/medgemma-4b-it")

# System prompt for the multiple-choice benchmark mode (from the notebook).
MULTIPLE_CHOICE_SYSTEM_PROMPT = """You are a medical imaging expert. Your task is to provide ONLY a single letter answer.
Rules:
1. Respond with exactly one uppercase letter (A/B/C/D/E/F)
2. Do not add periods, explanations, or any other text
3. Do not use markdown or formatting
4. Do not restate the question
5. Do not explain your reasoning

Examples of valid responses:
A
B
C

Examples of invalid responses:
"A."
"Answer: B"
"C) This shows..."
"The answer is D"
"""

# System prompt for free-form clinical VQA.
FREE_FORM_SYSTEM_PROMPT = (
    "You are a medical imaging expert. Carefully analyze the provided medical "
    "image(s) and answer the question accurately and concisely, grounding your "
    "answer in the visual findings."
)


def validate_answer(response_text: str) -> Optional[str]:
    """Extract a single A-F letter from a model response (notebook logic)."""
    if not response_text:
        return None
    cleaned = response_text.strip().upper()
    # Tier 1: exact single letter.
    if len(cleaned) == 1 and cleaned in "ABCDEF":
        return cleaned
    # Tier 2: explicit answer phrases.
    for choice in "ABCDEF":
        if f"ANSWER: {choice}" in cleaned or f"ANSWER IS {choice}" in cleaned:
            return choice
    # Tier 3: "The single letter answer is: X".
    match = re.search(r"LETTER\s*(?:ANSWER\s*)?(?:IS:?)\s*([A-F])\b", cleaned)
    if match:
        return match.group(1)
    # Tier 4: word-boundary standalone letter.
    match = re.search(r"\b([A-F])\b", cleaned)
    if match:
        return match.group(1)
    return None


class VQAMedGemmaInput(BaseModel):
    """Input schema for the MedGemma VQA tool."""

    image_path: Union[str, List[str]] = Field(
        ...,
        description=(
            "REQUIRED. Path to the medical image, or a list of paths when several "
            "images (e.g. multiple views) inform the same question. This field is "
            "mandatory and must always be provided (e.g. "
            "'data/ChexMM/figures/11583/figure_1.jpg')."
        ),
    )
    question: str = Field(
        ..., description="The question to ask about the medical image(s)."
    )
    mode: str = Field(
        "free",
        description=(
            "'free' for a descriptive answer (default), or 'multiple_choice' to "
            "constrain the answer to a single A-F letter."
        ),
    )


class VQAMedGemmaTool:
    """
    Answers questions about medical images using the MedGemma vision-language model.

    The model and processor are loaded once on first use and cached on the instance.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: Optional[str] = None,
                 quant: Optional[str] = None):
        # Model checkpoint: arg > MEDGEMMA_MODEL env > default.
        self.model_name = model_name
        # Allow forcing the compute device via MEDGEMMA_DEVICE (e.g. "cpu" to keep
        # MedGemma off the Metal GPU on memory-constrained Macs, leaving the GPU
        # watermark budget for Ollama). An explicit `device` arg wins over the env.
        self.device = device or os.environ.get("MEDGEMMA_DEVICE") or None
        # Quantization: arg > MEDGEMMA_QUANT env > "auto" (4-bit on CUDA, else bf16).
        # One of: auto | 4bit | 8bit | none. See tools/quant.py.
        self.quant = quant or os.environ.get("MEDGEMMA_QUANT") or "auto"
        self.model = None
        self.processor = None

    def _load_model(self):
        """Lazily load MedGemma + its processor (mirrors notebook `get_model`)."""
        if self.model is not None and self.processor is not None:
            return

        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        # MedGemma is a gated repo: authenticate with an HF token if provided.
        # Set HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) in your environment / .env, and
        # request access at https://huggingface.co/google/medgemma-4b-it.
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        )
        auth_kwargs = {"token": hf_token} if hf_token else {}

        print(f"[vqa_medgemma] Loading model: {self.model_name} ...")
        self.processor = AutoProcessor.from_pretrained(self.model_name, **auth_kwargs)

        # bitsandbytes quantization (4-/8-bit) needs `accelerate` for device
        # dispatch; without it we fall back to a full bf16 load so the tool works.
        try:
            import accelerate  # noqa: F401
            has_accelerate = True
        except ImportError:
            has_accelerate = False

        model_kwargs = dict(auth_kwargs)

        # Match the reference notebook, which loads MedGemma without forcing an
        # attention implementation (it uses the model's default). Only set one if
        # MEDGEMMA_ATTN is explicitly provided (e.g. "eager" or "sdpa").
        attn_impl = os.environ.get("MEDGEMMA_ATTN")
        if attn_impl:
            model_kwargs["attn_implementation"] = attn_impl

        # Resolve the requested quantization into model kwargs (auto|4bit|8bit|none).
        from .quant import resolve_quant
        qk = resolve_quant(self.quant, torch, log_prefix="[vqa_medgemma] ")
        use_quant = qk.pop("quantized")
        model_kwargs.update(qk)

        # A device forced via arg/MEDGEMMA_DEVICE must be honored exactly, so we
        # skip accelerate's device_map="auto" (which would auto-place on the GPU)
        # and move the model ourselves below.
        forced_device = self.device is not None

        if use_quant:
            # bitsandbytes places the model on the GPU itself via device_map. When a
            # device is forced (e.g. MEDGEMMA_DEVICE=cuda:1 to pin this model to a
            # specific GPU on a multi-GPU box), pin the whole model there instead of
            # letting "auto" spread/choose GPU 0.
            model_kwargs["device_map"] = self.device if forced_device else "auto"
        elif has_accelerate and not forced_device:
            model_kwargs["device_map"] = "auto"

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name, **model_kwargs
        )

        # Resolve the device (used for manual placement and at inference time).
        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        # When we didn't hand placement to accelerate's device_map, the model is
        # on CPU after loading — move it to the resolved/forced device ourselves.
        if use_quant:
            pass  # bitsandbytes already placed it on the GPU via device_map.
        elif forced_device or not has_accelerate:
            self.model = self.model.to(self.device)

        self.model.eval()
        print(f"[vqa_medgemma] Model loaded on {self.device}.")

    @staticmethod
    def _normalize_paths(image_path: Union[str, List[str]]) -> List[str]:
        if isinstance(image_path, str):
            return [image_path]
        return list(image_path)

    def _run_inference(self, image_paths: List[str], question: str, system_prompt: str,
                       max_new_tokens: int) -> str:
        """Run a MedGemma forward pass and return the decoded response text."""
        import torch
        from PIL import Image

        # Build the multimodal user content: images followed by the question.
        content = []
        for path in image_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Image not found: {path}")
            content.append({"type": "image", "image": Image.open(path).convert("RGB")})
        content.append({"type": "text", "text": question})

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]

        inputs = None
        output = None
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device, dtype=torch.bfloat16)

            input_len = inputs["input_ids"].shape[-1]

            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    use_cache=True,
                )

            gen_ids = output[0][input_len:]
            response = self.processor.decode(
                gen_ids, skip_special_tokens=True
            ).strip()

            # An empty response means the model produced no *visible* text. The usual
            # culprit is an immediate end-of-turn/EOS (a chat-template/prompt-format
            # mismatch for this checkpoint), which `skip_special_tokens=True` hides. Dump
            # the generated token count and the raw decode (keeping special tokens) so the
            # failure is diagnosable instead of silently becoming an empty answer.
            if not response:
                raw_with_special = self.processor.decode(
                    gen_ids, skip_special_tokens=False
                )
                print(
                    f"[vqa_medgemma] WARNING: empty response. "
                    f"generated {gen_ids.shape[-1]} token(s); "
                    f"first ids={gen_ids[:10].tolist()}; "
                    f"raw(with special tokens)={raw_with_special!r}"
                )

            return response
        finally:
            # Always release GPU buffers, including on the OOM path. Otherwise a
            # single failed generate() leaks its activation/KV allocations and
            # permanently shrinks the budget, making every later call OOM too.
            del inputs, output
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def __call__(self, image_path: Union[str, List[str]], question: str,
                 mode: str = "free") -> dict:
        image_paths = self._normalize_paths(image_path)

        try:
            self._load_model()
        except Exception as e:
            return {
                "image_path": image_path,
                "question": question,
                "mode": mode,
                "error": f"Failed to load MedGemma model: {e}",
                "status": "error",
            }

        is_mc = mode.strip().lower() in ("multiple_choice", "mc", "multiple-choice")
        system_prompt = MULTIPLE_CHOICE_SYSTEM_PROMPT if is_mc else FREE_FORM_SYSTEM_PROMPT
        max_new_tokens = 5 if is_mc else 512

        # Peak GPU memory for one forward pass scales with the number of images
        # packed into the call (each image adds vision tokens to the sequence). On a
        # memory-constrained GPU a multi-image item can exceed capacity even when the
        # weights fit. So on a CUDA OOM we free memory and retry with progressively
        # fewer images, turning a hard failure into a partial-but-useful read instead
        # of an error. MEDGEMMA_MAX_IMAGES caps the first attempt up front.
        import torch

        max_images_env = os.environ.get("MEDGEMMA_MAX_IMAGES")
        if max_images_env and max_images_env.isdigit():
            cap = max(1, int(max_images_env))
            if len(image_paths) > cap:
                print(
                    f"[vqa_medgemma] capping {len(image_paths)} images to "
                    f"MEDGEMMA_MAX_IMAGES={cap}"
                )
                image_paths = image_paths[:cap]

        # Attempt with the full set, then halve down to a single image on OOM.
        attempts = []
        n = len(image_paths)
        while n >= 1:
            attempts.append(n)
            if n == 1:
                break
            n = max(1, n // 2)

        # OOM is OutOfMemoryError on recent torch, a plain RuntimeError on older.
        oom_types = (RuntimeError,)
        if hasattr(torch.cuda, "OutOfMemoryError"):
            oom_types = (torch.cuda.OutOfMemoryError, RuntimeError)

        def _is_oom(err: Exception) -> bool:
            if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(
                err, torch.cuda.OutOfMemoryError
            ):
                return True
            return isinstance(err, RuntimeError) and "out of memory" in str(err).lower()

        raw_response = None
        last_error = None
        for n_imgs in attempts:
            subset = image_paths[:n_imgs]
            try:
                raw_response = self._run_inference(
                    subset, question, system_prompt, max_new_tokens
                )
                if n_imgs < len(image_paths):
                    print(
                        f"[vqa_medgemma] succeeded with {n_imgs}/{len(image_paths)} "
                        f"images after OOM retry (answer is based on a subset)."
                    )
                break
            except oom_types as e:
                if not _is_oom(e):
                    last_error = e
                    break
                last_error = e
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(
                    f"[vqa_medgemma] CUDA OOM with {n_imgs} image(s); retrying with fewer."
                    if n_imgs > 1
                    else "[vqa_medgemma] CUDA OOM even with a single image."
                )
                continue
            except Exception as e:
                last_error = e
                break

        if raw_response is None:
            return {
                "image_path": image_path,
                "question": question,
                "mode": mode,
                "error": f"Inference failed: {last_error}",
                "status": "error",
            }

        result = {
            "image_path": image_path,
            "question": question,
            "mode": "multiple_choice" if is_mc else "free",
            "raw_response": raw_response,
            "status": "output",
        }
        if is_mc:
            result["answer"] = validate_answer(raw_response)
        else:
            result["answer"] = raw_response
        return result


# Instantiate the tool (model loads lazily on first invoke).
vqa_medgemma_tool = VQAMedGemmaTool()

# Wrap for LangChain compatibility.
vqa_medgemma_assistant = StructuredTool.from_function(
    func=vqa_medgemma_tool,
    name="vqa_medgemma_assistant",
    description=(
        "General-purpose visual question answering for medical images using the "
        "MedGemma vision-language model. Takes one or more image paths and a free-text "
        "question and returns a descriptive answer. "
        "REQUIRED ARGUMENTS: 'image_path' (the path to the image, e.g. "
        "'data/ChexMM/figures/11583/figure_1.jpg') and 'question'. You MUST always pass "
        "'image_path' — the tool cannot run without it. "
        "USE THIS WHEN: you need an open-ended description of what an image shows, or "
        "to answer a question that the specialized tools (classification, grounding, "
        "segmentation, report generation) do not directly cover. "
        "PREFER mode='free' and reason over the description yourself. Do NOT use "
        "mode='multiple_choice' to outsource a multiple-choice decision: it returns a "
        "single bare A-F letter from a small model that is biased and frequently wrong, "
        "and it cannot see the answer options. Always select the final letter yourself "
        "by combining this tool's findings with the specialized tools, never by copying "
        "a letter the tool returns. For questions about location/laterality, findings, "
        "or anatomy, call xray_phrase_grounding, chest_xray_classification, or "
        "chest_xray_region_segmentation first — they are more reliable than VQA."
    ),
    args_schema=VQAMedGemmaInput,
)


# Example usage (uncomment to test in your environment):
# result = vqa_medgemma_assistant.invoke({
#     "image_path": "assets/Atelectasis.jpg",
#     "question": "Is there evidence of cardiomegaly in this chest X-ray?",
#     "mode": "free",
# })
# print(result)
