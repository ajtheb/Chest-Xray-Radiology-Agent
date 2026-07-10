"""
Shared quantization helper for the HuggingFace-backed tools (MedGemma VQA,
MAIRA-2 grounding).

Turns a human-friendly quantization choice into the right `from_pretrained`
kwargs, degrading gracefully when the hardware/libraries can't honor it:

  * "4bit" / "nf4" / "int4"  -> bitsandbytes NF4 (double-quant, bf16 compute)
  * "8bit" / "int8"          -> bitsandbytes 8-bit
  * "none" / "bf16" / "full" -> no quantization, bf16 weights
  * "auto" (default)         -> 4-bit on CUDA when bitsandbytes is available,
                                otherwise full bf16

bitsandbytes quantization needs both a CUDA GPU and `accelerate` (for the device
dispatch it relies on). When either is missing, any quantized choice falls back
to bf16 with a printed warning so the tool still loads.
"""

# Accepted aliases for each canonical mode.
_FOURBIT = {"4bit", "4-bit", "int4", "nf4"}
_EIGHTBIT = {"8bit", "8-bit", "int8"}
_NONE = {"none", "off", "no", "bf16", "bfloat16", "fp16", "full", "fp32"}

# The set of values accepted by `resolve_quant` (handy for argparse `choices`).
VALID_QUANT = ["auto", "4bit", "8bit", "none"]


def _bnb_available() -> bool:
    """True only if bitsandbytes + accelerate + the transformers config exist."""
    try:
        import bitsandbytes  # noqa: F401
        import accelerate  # noqa: F401
        from transformers import BitsAndBytesConfig  # noqa: F401
        return True
    except Exception:
        return False


def resolve_quant(quant, torch, log_prefix: str = "") -> dict:
    """Translate a quantization choice into model kwargs.

    Args:
        quant: requested mode (see module docstring); None/"" means "auto".
        torch: the imported torch module (passed in so this stays import-cheap).
        log_prefix: prefix for the explanatory print (e.g. "[vqa_medgemma] ").

    Returns:
        dict with EITHER "quantization_config" (bitsandbytes) OR "torch_dtype" (bf16),
        plus a "quantized" bool flag the caller must pop before passing the rest
        to `from_pretrained`.
    """
    mode = (quant or "auto").strip().lower()
    cuda = torch.cuda.is_available()

    if mode in _FOURBIT:
        want = "4bit"
    elif mode in _EIGHTBIT:
        want = "8bit"
    elif mode in _NONE:
        want = "none"
    elif mode == "auto":
        want = "4bit" if cuda else "none"
    else:
        print(f"{log_prefix}Unknown quantization '{quant}'; falling back to auto.")
        want = "4bit" if cuda else "none"

    if want in ("4bit", "8bit"):
        if not cuda:
            print(f"{log_prefix}{want} requested but no CUDA GPU; using bf16 instead.")
        elif not _bnb_available():
            print(f"{log_prefix}{want} requested but bitsandbytes/accelerate "
                  f"unavailable; using bf16 instead.")
        else:
            from transformers import BitsAndBytesConfig

            if want == "4bit":
                cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                cfg = BitsAndBytesConfig(load_in_8bit=True)
            print(f"{log_prefix}Loading in {want} (bitsandbytes).")
            # Also pin the *non-quantized* modules (embeddings, layernorms, vision
            # tower) to bf16. Without this they load in the default precision (fp32)
            # while inference casts the inputs to bf16, and that dtype mismatch
            # corrupts the forward pass — NaN logits under 4-bit (all-<pad> output),
            # vocab-wide garbage under 8-bit. bf16 here matches both the 4-bit compute
            # dtype above and the input cast in _run_inference.
            return {"quantization_config": cfg, "torch_dtype": torch.bfloat16,
                    "quantized": True}

    # No quantization (explicit, or graceful fallback): full-precision bf16.
    return {"torch_dtype": torch.bfloat16, "quantized": False}
