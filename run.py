"""
Run the medical-assistant orchestrator over the ChexMM (chest-agent-bench) dataset
and evaluate multiple-choice accuracy.

This mirrors the orchestrator setup in `main.py` (same LLM backends + tool set and
the `Agent` workflow) and the evaluation methodology in
`evaluate-chest-mm-bench-medgemma-1-5-4b.ipynb` (per-item single-letter prediction,
overall + per-category accuracy, incremental JSON dump).

Unlike `main.py`, queries are driven per dataset item so each question is answered
with its own image path(s) rather than a fixed placeholder image.

Usage:
    # OpenAI backend (reads OPENAI_API_KEY from env / .env)
    python run.py --model-type openai --chatgpt-model gpt-4o --max-questions 50

    # Local Ollama backend
    python run.py --model-type ollama --ollama-model llama3.2:3b -n 5

API keys are read from the environment (OPENAI_API_KEY / HYPERBOLIC_API_KEY) or a
.env file — never hardcode them.

Experiment layout — every run is a self-contained directory so experiments with
different orchestrator models never collide and stay easy to document/compare:

    results/
      <model_type>_<model-slug>_<timestamp>/   # one experiment run
        config.json        full run config (model, params, dataset, tools)
        predictions.json   per-item predictions
        eval.json          overall + per-category accuracy
        logs/              per-item tool-call traces (tool_calls_<query_id>.json)
      experiments.csv      append-only manifest, one row per run

Override the location with --results-root / --exp-name.
"""

import os
import re
import json
import uuid
import base64
import mimetypes
import argparse
import traceback
import warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from dotenv import load_dotenv
from transformers import logging as hf_logging

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from medical_assistant.agent.agent import Agent
from medical_assistant.utils.utils import load_prompts_from_file
from medical_assistant.tools.quant import VALID_QUANT as QUANT_CHOICES

# Orchestrator tool: MedGemma VQA only (imported lazily in build_tools, since it
# loads a heavy gated HF model).

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()
_ = load_dotenv()


# Evaluation categories from the MedRAX / ChestAgentBench paper (notebook).
CATEGORIES = [
    "Detection", "Classification", "Localization",
    "Comparison", "Relationship", "Diagnosis", "Characterization",
]


# ── Answer parsing (from the reference notebook's validate_answer) ────────────
def validate_answer(response_text: str):
    """Extract a single A-F letter from any model response format.

    The prompt asks the model to *end* with 'Answer: X', and chain-of-thought
    responses often mention several choice letters along the way, so we always
    prefer the *last* explicit answer marker rather than the first one (and never
    rank by letter order, which would bias toward 'A').
    """
    if not response_text:
        return None
    cleaned = response_text.strip().upper()
    if len(cleaned) == 1 and cleaned in "ABCDEF":
        return cleaned

    # Explicit answer markers: "ANSWER: D", "ANSWER IS D", "ANSWER = D",
    # "ANSWER - D", optional markdown/punctuation around the letter. Take the last.
    matches = re.findall(r"ANSWER\s*(?:IS|:|=|-)\s*\**\s*([A-F])\b", cleaned)
    if matches:
        return matches[-1]

    # "(THE) LETTER (ANSWER) IS D" style. Take the last.
    matches = re.findall(r"LETTER\s*(?:ANSWER\s*)?(?:IS:?)\s*([A-F])\b", cleaned)
    if matches:
        return matches[-1]

    # Last-ditch fallback: a standalone A-F letter. Require a non-alphabetic
    # delimiter on both sides so the English article "a" (upper-cased to "A")
    # and other prose letters don't get mistaken for an answer, and take the
    # last such hit since the answer is meant to come at the end.
    matches = re.findall(r"(?:^|[^A-Z])([A-F])(?:[^A-Z]|$)", cleaned)
    if matches:
        return matches[-1]
    return None


# ── LLM backend (mirrors main.py get_llm) ─────────────────────────────────────
def get_llm(model_type="openai", chatgpt_model="gpt-4o", ollama_model="llama3.1",
            hyperbolic_model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            temperature=0.7, top_p=0.95, extra_kwargs=None):
    extra_kwargs = extra_kwargs or {}
    if model_type == "openai":
        return ChatOpenAI(model=chatgpt_model, temperature=temperature, top_p=top_p, **extra_kwargs)
    elif model_type == "ollama":
        return ChatOllama(model=ollama_model, temperature=temperature)
    elif model_type == "hyperbolic":
        return ChatOpenAI(model=hyperbolic_model, temperature=temperature, top_p=top_p, **extra_kwargs)
    raise ValueError("Invalid model_type. Use 'openai', 'ollama', or 'hyperbolic'.")


# ── Tools: VQA + classification + grounding + report gen + region segmentation ──
def build_tools():
    """Return the orchestrator tools — the MedGemma VQA assistant, the UniChest
    chest X-ray classification assistant, the MAIRA-2 phrase-grounding assistant,
    the MedRAX report-generation assistant, and the MedRAX region-segmentation
    assistant.

    Imported lazily so importing run.py stays cheap; the models load on each
    tool's first invocation (classification serves cached predictions first).
    """
    from medical_assistant.tools.vqa_medgemma import vqa_medgemma_assistant
    from medical_assistant.tools.classification import chest_xray_classification_assistant
    from medical_assistant.tools.grounding import xray_phrase_grounding_assistant
    from medical_assistant.tools.report_generation import chest_xray_report_generation_assistant
    from medical_assistant.tools.region_segmentation import chest_xray_region_segmentation_assistant
    return [
        vqa_medgemma_assistant,
        chest_xray_classification_assistant,
        xray_phrase_grounding_assistant,
        chest_xray_report_generation_assistant,
        chest_xray_region_segmentation_assistant,
    ]


# ── Dataset loading (notebook get_image_paths logic) ──────────────────────────
def get_image_paths(item: dict, base_dir: str):
    """Resolve full image paths for a benchmark item (flat or nested subfigure)."""
    paths = []
    raw = item.get("images", [])
    if raw and isinstance(raw[0], str):
        for p in raw:
            full = os.path.join(base_dir, p)
            if os.path.exists(full):
                paths.append(full)
            else:
                print(f"  [WARN] Image not found: {full}")
    elif raw and isinstance(raw[0], dict):
        for fig in raw:
            for subfig in fig.get("subfigures", []):
                full = os.path.join(base_dir, subfig.get("local_path", ""))
                if os.path.exists(full):
                    paths.append(full)
    return paths


def load_dataset(metadata_path: str, max_questions=None):
    data = []
    with open(metadata_path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    if max_questions:
        data = data[:max_questions]
    return data


# ── Single-item orchestration ─────────────────────────────────────────────────
SINGLE_LETTER_INSTRUCTION = (
    "Answer this multiple-choice question correctly using chain-of-thought reasoning "
    "after carefully evaluating the choices. Use tools to complement your reasoning. "
    "After reasoning, end your response with a line in the exact form 'Answer: X' "
    "where X is a single letter (A/B/C/D/E/F)."
)


def build_prompt(item: dict, image_paths: list) -> str:
    if len(image_paths) == 1:
        img_line = f"Image Path: '{image_paths[0]}'"
    elif image_paths:
        listed = ", ".join(f"'{p}'" for p in image_paths)
        img_line = f"Image Paths ({len(image_paths)} images): {listed}"
    else:
        img_line = "Image Path: (no image available)"
    return f"{SINGLE_LETTER_INSTRUCTION}\n{img_line}\nQuery: {item['question']}"


def encode_image_block(path: str) -> dict:
    """Encode an image file as an OpenAI-style multimodal ``image_url`` block.

    Mirrors MedRAX's `interface.py`, which attaches the base64 image alongside the
    text path so the orchestrator LLM actually *sees* the X-ray (the path is kept
    in the text prompt for the tools to re-load).
    """
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def build_message_content(prompt: str, image_paths: list, attach_images: bool):
    """Return the ``HumanMessage`` content for one item.

    With ``attach_images`` (vision-capable backends), the text prompt — which still
    carries the file paths for the tools — is followed by one ``image_url`` block per
    image so the orchestrator can reason over the pixels directly. Otherwise just the
    text prompt is returned (text-only backends can't consume image blocks).
    """
    if not (attach_images and image_paths):
        return prompt
    content = [{"type": "text", "text": prompt}]
    for p in image_paths:
        try:
            content.append(encode_image_block(p))
        except OSError as e:
            print(f"  [WARN] could not encode image {p}: {e}")
    return content


VQA_TOOL_NAME = "vqa_medgemma_assistant"


def build_vqa_describe_prompt(question: str) -> str:
    """Turn a benchmark MCQ into a description request for the forced VQA read.

    The forced read exists to give the blind text-only orchestrator a vision-grounded
    *description* to reason over — not to outsource the multiple-choice decision to the
    small VQA model. Forwarding the raw MCQ (options and all) asks MedGemma to pick a
    letter, which it does poorly and which can trigger an immediate end-of-turn (empty)
    response. Instead we ask for a thorough free-text description of the relevant
    findings, passing the original question only as *context* for what to focus on.
    """
    return (
        "Describe this chest X-ray in detail as if dictating findings to a radiologist "
        "who cannot see the image. Report all visible abnormalities and their location "
        "and laterality (left/right, upper/middle/lower zones): lung opacities, nodules "
        "or masses (note size, number, distribution, and any cavitation), consolidation "
        "or infiltrates, pleural effusion, pneumothorax, the cardiac silhouette and "
        "mediastinum, bones, and any devices. Do NOT answer any multiple-choice options "
        "or give a single-letter answer — provide only a descriptive narrative of what "
        "you actually see.\n\n"
        f"Focus your description on details relevant to this question:\n{question}"
    )


def run_forced_vqa(agent: Agent, image_paths: list, question: str, query_id):
    """Deterministically run the MedGemma VQA tool for a descriptive read of the image(s).

    In text-only mode the orchestrator LLM never sees the pixels — its only view of
    the X-ray is whatever the tools report. Left to its own devices the model often
    skips the one tool that actually *describes* the image (in the qwen3:8b baseline
    it called ``vqa_medgemma_assistant`` zero times) and instead parrots the nearest
    classifier label, which can't represent diagnoses outside its label set. So we
    always obtain a free-form, vision-grounded description up front and feed it in as
    evidence rather than hoping the model elects to call the tool.

    Returns ``(findings_text, log_entry)``, or ``(None, None)`` when there is no image,
    the tool is unavailable, or the read fails.
    """
    tool = agent.tools.get(VQA_TOOL_NAME)
    if tool is None or not image_paths:
        return None, None
    # Single path stays a string; multiple subfigures are passed as a list so the
    # one read reasons over all views together (the tool accepts either).
    img_arg = image_paths[0] if len(image_paths) == 1 else image_paths
    # Ask for a description (not the MCQ answer): the text-only orchestrator needs a
    # vision-grounded read of the pixels it cannot see, then picks the letter itself.
    describe_question = build_vqa_describe_prompt(question)
    args = {"image_path": img_arg, "question": describe_question, "mode": "free"}
    try:
        result = tool.invoke(args)
    except Exception as e:
        # Print the full traceback so a load/inference failure isn't invisible —
        # otherwise a broken forced read looks identical to force-vqa being off.
        print(f"  [WARN] forced VQA raised an exception for {query_id}: {e!r}")
        traceback.print_exc()
        return None, None
    findings = result.get("answer") if isinstance(result, dict) else None
    if isinstance(result, dict) and result.get("status") == "error":
        # The tool caught the error internally and returned it in the payload; surface
        # the full message (model load / inference failures land here) for debugging.
        print(f"  [WARN] forced VQA returned an error for {query_id}: {result.get('error')}")
        return None, None
    if not findings:
        print(f"  [WARN] forced VQA produced no findings for {query_id}; result={result!r}")
        return None, None
    log_entry = {
        "query_id": query_id,
        "query": question,
        "tool_call_id": f"forced-vqa-{uuid.uuid4().hex[:8]}",
        "name": VQA_TOOL_NAME,
        "args": args,
        "content": str(result),
        "timestamp": datetime.now().isoformat(),
    }
    return findings, log_entry


def answer_item(agent: Agent, item: dict, base_dir: str, max_iterations: int = 10,
                logs_dir=None, attach_images: bool = False,
                force_vqa: bool = False) -> str:
    """Drive the agent workflow for one item and return its final text response.

    When ``logs_dir`` is given, per-item tool-call traces are written to
    ``<logs_dir>/tool_calls_<query_id>.json`` (the agent's standardized,
    per-experiment log location) instead of the legacy flat-``logs/`` fallback.

    When ``attach_images`` is set, the image pixels are attached to the orchestrator
    message (vision backends) in addition to the text path; otherwise only the path
    text is sent.

    When ``force_vqa`` is set (text-only backends), a MedGemma VQA descriptive read
    of the image(s) is run up front and injected into the prompt as evidence, so the
    otherwise-blind orchestrator always has a vision-grounded description to reason
    from instead of relying on classifier labels alone.
    """
    image_paths = get_image_paths(item, base_dir)
    prompt = build_prompt(item, image_paths)
    query_id = item.get("question_id")

    # Tool-call log accumulator: collect across ALL agent turns. (With ``log_accumulator``
    # left as None, the agent's per-step save path opens the file in "w" mode each turn,
    # so only the final turn survives; an accumulator both fixes that and lets us seed
    # the forced VQA call below into the same trace.)
    log_accumulator = []

    if force_vqa and image_paths:
        findings, log_entry = run_forced_vqa(agent, image_paths, item["question"], query_id)
        if findings:
            prompt += (
                "\n\nPreliminary visual reading from the MedGemma vision model "
                "(an expert read of the actual image — treat it as evidence and "
                "corroborate it with the other tools, but do not ignore it):\n"
                f"{findings}"
            )
            log_accumulator.append(log_entry)

    content = build_message_content(prompt, image_paths, attach_images)

    state = {
        "messages": [HumanMessage(content=content)],
        "query_id": query_id,
        # Path (not str): the agent saves to `batch_log_path / tool_calls_<id>.json`.
        "batch_log_path": Path(logs_dir) if logs_dir else None,
        "original_query": item["question"],
        "log_accumulator": log_accumulator,
    }
    try:
        state = agent.workflow.invoke(state, {"recursion_limit": max_iterations})
    except GraphRecursionError:
        print(f"  [WARN] recursion limit reached for {query_id}")
    finally:
        # The agent appends each turn's tool calls to ``log_accumulator`` but (unlike
        # the no-accumulator path) never writes the file itself, so persist it here.
        if logs_dir and query_id is not None:
            with open(Path(logs_dir) / f"tool_calls_{query_id}.json", "w") as f:
                json.dump(log_accumulator, f, indent=4)
    return state["messages"][-1].content


# ── Evaluation (notebook evaluate_chestmm logic) ──────────────────────────────
def evaluate(predictions: list) -> dict:
    total = correct = skipped = 0
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)

    for entry in predictions:
        pred = entry.get("prediction")
        gt = entry.get("ground_truth", "").strip().upper()
        if pred is None:
            skipped += 1
            continue
        total += 1
        is_correct = pred.strip().upper() == gt
        if is_correct:
            correct += 1
        for cat in entry.get("categories", []):
            cat_title = cat.strip().title()
            cat_total[cat_title] += 1
            if is_correct:
                cat_correct[cat_title] += 1

    per_cat = {}
    for cat in CATEGORIES:
        t, c = cat_total.get(cat, 0), cat_correct.get(cat, 0)
        per_cat[cat] = {"correct": c, "total": t,
                        "accuracy": round(c / t * 100, 1) if t else 0.0}

    return {
        "overall": {
            "correct": correct, "total": total, "skipped": skipped,
            "accuracy": round(correct / total * 100, 1) if total else 0.0,
        },
        "per_category": per_cat,
    }


def print_results(results: dict, model_name: str = "Orchestrator"):
    ov = results["overall"]
    print(f"\n{'=' * 55}")
    print(f"  ChexMM-Bench Results — {model_name}")
    print(f"{'=' * 55}")
    print(f"  Overall Accuracy : {ov['accuracy']:.1f}%  "
          f"({ov['correct']}/{ov['total']})  |  Skipped: {ov['skipped']}")
    print("\n  Per-Category Accuracy:")
    print(f"  {'-' * 45}")
    for cat, stats in results["per_category"].items():
        print(f"  {cat:<20}  {stats['accuracy']:.1f}%  ({stats['correct']}/{stats['total']})")
    print(f"{'=' * 55}\n")


# ── Experiment layout ─────────────────────────────────────────────────────────
# Every run is a self-contained directory so experiments with different
# orchestrator models never collide and stay easy to document/compare:
#
#   <results-root>/<experiment>/
#       config.json        full run config (model, params, dataset, tools, host)
#       predictions.json    per-item predictions
#       eval.json           overall + per-category accuracy
#       logs/               per-item tool-call traces (tool_calls_<query_id>.json)
#   <results-root>/experiments.csv   append-only manifest, one row per run
def slugify(text: str) -> str:
    """Filesystem-safe slug for model names like 'meta-llama/Llama-3.1:8b'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-").lower()


def make_experiment_name(model_type: str, model_id: str, timestamp: str) -> str:
    return f"{slugify(model_type)}_{slugify(model_id)}_{timestamp}"


def append_manifest(manifest_path: str, row: dict) -> None:
    """Append one experiment summary row to <results-root>/experiments.csv."""
    import csv
    fields = ["experiment", "timestamp", "model_type", "model", "temperature",
              "top_p", "num_questions", "overall_accuracy", "correct", "total",
              "skipped", "results_dir"]
    write_header = not os.path.exists(manifest_path)
    with open(manifest_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Run orchestrator over ChexMM and evaluate")
    # Model config (mirrors main.py).
    parser.add_argument("--model-type", default="openai", choices=["openai", "ollama", "hyperbolic"])
    parser.add_argument("--chatgpt-model", default="gpt-4o")
    parser.add_argument("--ollama-model", default="llama3.1")
    parser.add_argument("--hyperbolic-model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--hyperbolic-base-url", default="https://api.hyperbolic.xyz/v1")
    parser.add_argument("--prompt-file", default="medical_assistant/prompts/system_prompts.txt")
    # Tool model config (threaded to the tools via env vars before they load).
    parser.add_argument("--medgemma-model", default=None,
                        help="MedGemma VQA checkpoint (default: google/medgemma-4b-it).")
    parser.add_argument("--medgemma-quant", default=None, choices=QUANT_CHOICES,
                        help="MedGemma quantization: auto (4-bit on CUDA, else bf16), "
                             "4bit, 8bit, or none. Default: auto.")
    parser.add_argument("--maira-quant", default=None, choices=QUANT_CHOICES,
                        help="MAIRA-2 grounding quantization: auto, 4bit, 8bit, none. "
                             "Default: auto.")
    parser.add_argument("--medgemma-device", default=None,
                        help="Force MedGemma onto a specific device (e.g. 'cuda:0', "
                             "'cuda:1', 'cpu'). Use with --maira-device to split the "
                             "two models across GPUs on a multi-GPU box (e.g. T4 x2).")
    parser.add_argument("--maira-device", default=None,
                        help="Force MAIRA-2 onto a specific device (e.g. 'cuda:1'). "
                             "Pair with --medgemma-device to keep each model on its "
                             "own GPU and avoid out-of-memory collisions.")
    # Dataset / run config.
    parser.add_argument("--data-dir", default="data/ChexMM", help="ChexMM dataset root")
    parser.add_argument("--metadata-path", default=None, help="Override metadata.jsonl path")
    # Experiment layout: each run lives in <results-root>/<experiment>/.
    parser.add_argument("--results-root", default="results",
                        help="Root directory holding one sub-directory per experiment.")
    parser.add_argument("--exp-name", default=None,
                        help="Experiment dir name (default: <model_type>_<model-slug>_<timestamp>).")
    parser.add_argument("--output-file", default=None,
                        help="[deprecated] Ignored; results now go to "
                             "<results-root>/<experiment>/predictions.json.")
    parser.add_argument("-n", "--limit", "--max-questions", dest="max_questions",
                        type=int, default=None,
                        help="Run only the first N rows (e.g. -n 5 for a quick smoke test). Default: all rows.")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed question IDs")
    parser.add_argument("--max-iterations", type=int, default=10, help="Agent recursion limit per item")
    parser.add_argument("--model-name", default=None, help="Display name in the results table")
    parser.add_argument("--attach-images", default="auto", choices=["auto", "yes", "no"],
                        help="Attach image pixels to the orchestrator message (as MedRAX does), "
                             "not just the path. 'auto' (default) enables it for the OpenAI backend "
                             "only; use 'yes' for a vision-capable hyperbolic/ollama model, 'no' to "
                             "send the path text only (text-only models).")
    parser.add_argument("--force-vqa", default="auto", choices=["auto", "yes", "no"],
                        help="Force a MedGemma VQA descriptive read of each image up front and feed "
                             "it to the orchestrator as evidence. 'auto' (default) enables it "
                             "whenever images are NOT attached (text-only mode, where the orchestrator "
                             "is otherwise blind); 'no' disables it; 'yes' forces it even in vision mode.")
    args = parser.parse_args()

    if args.output_file:
        print("[WARN] --output-file is deprecated and ignored; results are written to "
              "<results-root>/<experiment>/. See --results-root / --exp-name.")

    metadata_path = args.metadata_path or os.path.join(args.data_dir, "metadata.jsonl")
    base_dir = args.data_dir

    # Resolve the orchestrator model id (backend-specific) and display name.
    model_id = {"openai": args.chatgpt_model, "ollama": args.ollama_model,
                "hyperbolic": args.hyperbolic_model}[args.model_type]
    model_name = args.model_name or f"{args.model_type}:{model_id}"

    # Whether to attach image pixels to the orchestrator message. 'auto' enables it
    # for OpenAI (reliably vision-capable); other backends must opt in via 'yes'
    # since their default models (e.g. llama3.1-8b, llama3.2:3b) are text-only.
    attach_images = {"yes": True, "no": False,
                     "auto": args.model_type == "openai"}[args.attach_images]
    if attach_images:
        print("  Attaching image pixels to the orchestrator message (vision mode).")
    else:
        print("  Sending image paths as text only (orchestrator relies on tools for vision).")

    # In text-only mode the orchestrator is blind, so force a MedGemma VQA descriptive
    # read of each image up front (see run_forced_vqa). Pointless when pixels are
    # already attached (vision mode), and disableable via --force-vqa no.
    force_vqa = {"yes": True, "no": False,
                 "auto": not attach_images}[args.force_vqa]
    if force_vqa:
        print("  Forcing a MedGemma VQA read of every image (text-only vision grounding).")

    # ── Build the self-contained experiment directory ────────────────────────
    run_start = datetime.now()
    timestamp = run_start.strftime("%Y%m%d_%H%M%S")
    exp_name = args.exp_name or make_experiment_name(args.model_type, model_id, timestamp)
    exp_dir = os.path.join(args.results_root, exp_name)
    logs_dir = os.path.join(exp_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    predictions_path = os.path.join(exp_dir, "predictions.json")
    eval_path = os.path.join(exp_dir, "eval.json")
    config_path = os.path.join(exp_dir, "config.json")
    print(f"Experiment: {exp_name}\n  → {exp_dir}/")

    # ── API keys from the environment (never hardcoded) ──────────────────────
    extra_kwargs = {}
    if args.model_type == "openai":
        if os.environ.get("OPENAI_API_KEY"):
            extra_kwargs["api_key"] = os.environ["OPENAI_API_KEY"]
        extra_kwargs["base_url"] = args.openai_base_url
    elif args.model_type == "hyperbolic":
        key = os.environ.get("HYPERBOLIC_API_KEY")
        if not key:
            raise SystemExit("Set HYPERBOLIC_API_KEY in your environment / .env.")
        extra_kwargs["api_key"] = key
        extra_kwargs["base_url"] = args.hyperbolic_base_url

    llm = get_llm(
        model_type=args.model_type,
        chatgpt_model=args.chatgpt_model,
        ollama_model=args.ollama_model,
        hyperbolic_model=args.hyperbolic_model,
        temperature=args.temperature,
        top_p=args.top_p,
        extra_kwargs=extra_kwargs,
    )

    # Thread tool-model config to the (module-level) tool singletons via env vars,
    # which they read on first load. Must be set before build_tools() instantiates
    # them. Only override when the flag was passed, so existing env vars survive.
    if args.medgemma_model:
        os.environ["MEDGEMMA_MODEL"] = args.medgemma_model
    if args.medgemma_quant:
        os.environ["MEDGEMMA_QUANT"] = args.medgemma_quant
    if args.maira_quant:
        os.environ["MAIRA2_QUANT"] = args.maira_quant
    if args.medgemma_device:
        os.environ["MEDGEMMA_DEVICE"] = args.medgemma_device
    if args.maira_device:
        os.environ["MAIRA2_DEVICE"] = args.maira_device

    tools = build_tools()
    llm = llm.bind_tools(tools)

    prompts = load_prompts_from_file(args.prompt_file)
    agent = Agent(
        tools=tools,
        model=llm,
        log_tools=True,
        system_prompt=prompts["MEDICAL_ASSISTANT"],
        log_dir=logs_dir,
    )

    # ── Load data + optional resume ──────────────────────────────────────────
    data = load_dataset(metadata_path, args.max_questions)
    print(f"Loaded {len(data)} questions from {metadata_path}")

    # ── Persist run config up-front so the experiment is self-documenting ─────
    config = {
        "experiment": exp_name,
        "timestamp_start": run_start.isoformat(),
        "model": {
            "type": args.model_type,
            "name": model_id,
            "display_name": model_name,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "base_url": extra_kwargs.get("base_url"),
        },
        "dataset": {
            "data_dir": base_dir,
            "metadata_path": metadata_path,
            "max_questions": args.max_questions,
            "num_loaded": len(data),
        },
        "agent": {
            "max_iterations": args.max_iterations,
            "tools": list(agent.tools.keys()),
            "prompt_file": args.prompt_file,
            "system_prompt_key": "MEDICAL_ASSISTANT",
            "attach_images": attach_images,
            "force_vqa": force_vqa,
        },
        "tools_config": {
            "medgemma_model": os.environ.get("MEDGEMMA_MODEL", "google/medgemma-4b-it"),
            "medgemma_quant": os.environ.get("MEDGEMMA_QUANT", "auto"),
            "medgemma_device": os.environ.get("MEDGEMMA_DEVICE"),
            "maira_quant": os.environ.get("MAIRA2_QUANT", "auto"),
            "maira_device": os.environ.get("MAIRA2_DEVICE"),
        },
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    predictions = []
    completed_ids = set()
    if args.resume and os.path.exists(predictions_path):
        with open(predictions_path) as f:
            predictions = json.load(f)
        completed_ids = {r["question_id"] for r in predictions}
        print(f"Resuming: {len(completed_ids)} already done.")

    # ── Inference loop ───────────────────────────────────────────────────────
    for i, item in enumerate(data):
        q_id = str(item.get("question_id", item.get("case_id", i)))
        if q_id in completed_ids:
            continue

        gt = item["answer"].strip().upper()
        cats = [c.strip() for c in item.get("categories", "").split(",") if c.strip()]

        raw_response, predicted = "", None
        t0 = datetime.now()
        try:
            raw_response = answer_item(agent, item, base_dir, args.max_iterations,
                                       logs_dir=logs_dir, attach_images=attach_images,
                                       force_vqa=force_vqa)
            predicted = validate_answer(raw_response)
        except Exception as e:
            print(f"  [ERROR] q_id={q_id}: {e}")

        entry = {
            "question_id": q_id,
            "question": item["question"],
            "ground_truth": gt,
            "raw_response": raw_response,
            "prediction": predicted,
            "is_correct": (predicted == gt) if predicted else False,
            "categories": cats,
            "images": item.get("images", []),
            "timestamp": t0.isoformat(),
            "duration_sec": round((datetime.now() - t0).total_seconds(), 2),
        }
        predictions.append(entry)

        mark = "✓" if entry["is_correct"] else "✗"
        print(f"[{i + 1}/{len(data)}] {q_id}  pred={predicted} gt={gt} {mark}")
        # Print the model's final response so the parsed letter can be sanity-checked
        # against the actual text (e.g. confirm validate_answer picked the right letter).
        # print(f"  ── final response ──\n{raw_response}\n  ────────────────────")

        # Incremental save after every question.
        with open(predictions_path, "w") as f:
            json.dump(predictions, f, indent=2)

    print(f"\nDone. {len(predictions)} predictions saved to {predictions_path}")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    results = evaluate(predictions)
    print_results(results, model_name=model_name)
    results["experiment"] = exp_name
    results["model"] = config["model"]
    with open(eval_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Evaluation summary saved to {eval_path}")

    # ── Append a one-row summary to the cross-experiment manifest ─────────────
    ov = results["overall"]
    append_manifest(
        os.path.join(args.results_root, "experiments.csv"),
        {
            "experiment": exp_name,
            "timestamp": run_start.isoformat(),
            "model_type": args.model_type,
            "model": model_id,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "num_questions": ov["total"] + ov["skipped"],
            "overall_accuracy": ov["accuracy"],
            "correct": ov["correct"],
            "total": ov["total"],
            "skipped": ov["skipped"],
            "results_dir": exp_dir,
        },
    )
    print(f"Manifest updated: {os.path.join(args.results_root, 'experiments.csv')}")


if __name__ == "__main__":
    main()
