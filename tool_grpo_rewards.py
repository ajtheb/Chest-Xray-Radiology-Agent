"""
Reward functions for GRPO training of tool-calling on chest X-ray radiology
(MedRAX-style orchestrator). Single source of truth, imported by both the
training notebook (`math-grpo.ipynb`) and the tests.

Scope:
  Part A — FORMATTING
    A1. Syntax  — did the model emit a *parseable* JSON tool call of the right shape?
    A2. Argument match — do the emitted arguments match the chosen tool's schema
        (required args present, no unknown args, types correct, the given
        `image_path` faithfully passed through)?
  Part B — CLINICAL CORRECTNESS (partial)
    B4. Tool match — did the model pick the tool the example marks as `gold_tool`?
        Gated: only contributes when the example carries a `gold_tool`, and the
        weights are renormalized so `total` stays in [0, 1].
    B3. Final answer match — for multiple-choice examples (those carrying a
        `gold_answer` letter), does the completion end with the correct
        'Answer: X' (A–F)? Gated: only contributes when the example has a gold
        answer, and the weights are renormalized so `total` stays in [0, 1].

Still NOT scored: B1 classification accuracy, B2 grounding IoU. The reward is
returned as a *breakdown* dict so those drop in as extra weighted components
without touching the GRPO loop. See `compute_reward` / `reward_breakdown`.

The schemas below mirror the langchain tools in `medical_assistant/tools/`:
    vqa_medgemma_assistant            (image_path, question, mode)
    chest_xray_classification_assistant   (image_path, threshold)
    xray_phrase_grounding_assistant   (image_path, phrase, max_new_tokens)
    chest_xray_report_generation_assistant (image_path)
    chest_xray_region_segmentation_assistant (image_path)

The model is trained on Qwen3's NATIVE tool-calling format (Hermes-style),
which the chat template emits and which vLLM (`--tool-call-parser hermes`) / Ollama
parse back into `response.tool_calls`:

    <tool_call>
    {"name": "<tool>", "arguments": {<kwargs>}}
    </tool_call>

This is exactly the channel run.py's `llm.bind_tools(tools)` loop consumes, so a
checkpoint trained here is drop-in: serve it and point run.py at it
(`--model-type ollama/hyperbolic`). The reward grades the `<tool_call>` wrapper so
the policy is rewarded for emitting precisely what the orchestrator can parse.

Qwen3 thinking is left ON, so a completion looks like `<think>...</think>` followed
by the `<tool_call>`. Any `<think>...</think>` block is STRIPPED before parsing so
the reasoning preamble can't be mistaken for the call or pollute the final-answer
match (Ollama/vLLM strip it the same way at inference).
"""

from __future__ import annotations

import os
import re
import json
from typing import Any, Dict, List, Optional, Tuple


# ── Tool registry ─────────────────────────────────────────────────────────────
# `type` is one of: "str", "int", "float", "bool", "str|list" (image paths can be
# a single path or a list of views). `required` marks args the tool cannot run
# without. Kept deliberately small/declarative so the system prompt and the reward
# read from the SAME source — no drift between what the model is told and graded on.
TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "vqa_medgemma_assistant": {
        "description": "Answer a free-text or multiple-choice question about a chest "
                       "X-ray using the MedGemma vision-language model.",
        "params": {
            "image_path": {"type": "str|list", "required": True,
                           "description": "Path to the X-ray image (or list of views)."},
            "question":   {"type": "str", "required": True,
                           "description": "The question to ask about the image."},
            "mode":       {"type": "str", "required": False,
                           "description": "'multiple_choice' or 'free'.",
                           "enum": ["multiple_choice", "free"]},
        },
    },
    "chest_xray_classification_assistant": {
        "description": "Classify pathologies present in a chest X-ray (UniChest), "
                       "returning per-finding probabilities.",
        "params": {
            "image_path": {"type": "str|list", "required": True,
                           "description": "Path to the X-ray image."},
            "threshold":  {"type": "float", "required": False,
                           "description": "Probability cutoff for a positive finding."},
        },
    },
    "xray_phrase_grounding_assistant": {
        "description": "Localize a described finding in a chest X-ray (MAIRA-2), "
                       "returning bounding boxes.",
        "params": {
            "image_path":     {"type": "str|list", "required": True,
                               "description": "Path to the X-ray image."},
            "phrase":         {"type": "str", "required": True,
                               "description": "The finding to localize, e.g. 'pleural effusion'."},
            "max_new_tokens": {"type": "int", "required": False,
                               "description": "Generation length cap."},
        },
    },
    "chest_xray_report_generation_assistant": {
        "description": "Generate a radiology report (findings + impression) for a chest X-ray.",
        "params": {
            "image_path": {"type": "str|list", "required": True,
                           "description": "Path to the X-ray image."},
        },
    },
    "chest_xray_region_segmentation_assistant": {
        "description": "Segment anatomical regions / organs in a chest X-ray (PSPNet).",
        "params": {
            "image_path": {"type": "str|list", "required": True,
                           "description": "Path to the X-ray image."},
        },
    },
}

VALID_TOOLS = set(TOOL_SCHEMAS)

# Default reward weights. `tool` applies only to examples carrying a `gold_tool`,
# and `answer` only to multiple-choice examples; the applicable weights are
# renormalized per example so `total` stays in [0, 1] regardless of which
# components apply (see reward_breakdown).
DEFAULT_WEIGHTS = {"json": 0.4, "args": 0.3, "tool": 0.3, "answer": 0.3}


# ── Tool spec in Qwen's NATIVE tool-calling format ────────────────────────────
# run.py binds tools via `llm.bind_tools(tools)`; for a served Qwen2.5 model that
# relies on the model emitting Hermes-style <tool_call> blocks. The Qwen chat
# template injects the tool schemas ITSELF when you pass `tools=tools_openai_spec()`
# to `apply_chat_template`, so we do NOT hand-write a tool spec into a system
# prompt — we hand the template the OpenAI-function schema (the same shape
# langchain derives from the StructuredTools) and let it render the exact block the
# model was pretrained on. That keeps the training prompt identical to the one
# run.py builds at inference.
_JSON_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}


def _json_schema_for(param: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one registry param into a JSON-schema property."""
    t = param["type"]
    if t == "str|list":
        prop: Dict[str, Any] = {"anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}},
        ]}
    else:
        prop = {"type": _JSON_TYPES.get(t, "string")}
    prop["description"] = param.get("description", "")
    if "enum" in param:
        prop["enum"] = param["enum"]
    return prop


def tools_openai_spec() -> List[Dict[str, Any]]:
    """Render the registry as OpenAI-function specs for `apply_chat_template(tools=...)`.

    This matches the schema langchain produces from the StructuredTools in
    `medical_assistant/tools/`, so the prompt the model trains on matches the prompt
    run.py feeds the served model at inference.
    """
    specs = []
    for name, spec in TOOL_SCHEMAS.items():
        props = {p: _json_schema_for(s) for p, s in spec["params"].items()}
        required = [p for p, s in spec["params"].items() if s["required"]]
        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": {"type": "object", "properties": props, "required": required},
            },
        })
    return specs


# ── System prompt: SHARED with run.py's Agent (MEDICAL_ASSISTANT) ─────────────
# Training MUST condition on the SAME system prompt run.py serves at inference, or
# the GRPO policy is tuned for a prompt the orchestrator never uses (the single
# biggest source of train/inference drift). We therefore load MEDICAL_ASSISTANT from
# the very file run.py reads — `medical_assistant/prompts/system_prompts.txt` — using
# the same section parser. If that file isn't shipped alongside this module (e.g. a
# bare Kaggle upload of just tool_grpo_rewards.py), we fall back to a verbatim copy;
# keep the two in sync if the prompt file changes. Override the path with the
# SYSTEM_PROMPTS_FILE env var.
_MEDICAL_ASSISTANT_FALLBACK = (
    "You are an expert medical AI radiologist who can answer any medical questions and analyze medical images similar to a doctor.\n"
    "Solve using your vision and must use tools to enhance reasoning.\n"
    "If you need to look up some information before asking a follow up question, you are allowed to do that.\n"
    "Do NOT mention or call any function that is not in the registered tools.\n"
    "Choose the most specific tool for the question: use chest_xray_classification to decide which findings are present, "
    "xray_phrase_grounding and chest_xray_region_segmentation for anything about location, side, or anatomy, and "
    "chest_xray_report_generation for an overall summary; treat vqa_medgemma_assistant as a general fallback. Gather "
    "evidence from these tools before committing to an answer rather than relying on a single visual impression.\n"
    "You are responsible for selecting the final answer. Never copy a letter returned by a tool as your answer — tools "
    "provide evidence (findings, locations, probabilities), and you must reason from that evidence to the choice. "
    "Evaluate every option against the tool evidence and explicitly rule out the distractors before deciding.\n"
    "When answering a multiple-choice question, after your reasoning you MUST end your final response with a line in the "
    "exact form 'Answer: X', where X is a single letter (A/B/C/D/E/F) corresponding to the correct choice."
)


def _parse_prompts_file(path: str) -> Dict[str, str]:
    """Section parser matching medical_assistant.utils.load_prompts_from_file: lines
    join with '\\n' and each section is stripped."""
    prompts: Dict[str, str] = {}
    current, content = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                if current is not None:
                    prompts[current] = "\n".join(content).strip()
                current, content = line[1:-1], []
            elif line:
                content.append(line)
    if current is not None:
        prompts[current] = "\n".join(content).strip()
    return prompts


def load_medical_assistant_prompt() -> str:
    """MEDICAL_ASSISTANT prompt from run.py's prompts file, else the verbatim fallback."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.environ.get("SYSTEM_PROMPTS_FILE"),
        os.path.join(here, "medical_assistant", "prompts", "system_prompts.txt"),
        os.path.join(here, "system_prompts.txt"),
        "medical_assistant/prompts/system_prompts.txt",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            got = _parse_prompts_file(path).get("MEDICAL_ASSISTANT")
            if got:
                return got
    return _MEDICAL_ASSISTANT_FALLBACK


# Shared with run.py's Agent so the GRPO policy is optimized for the served prompt.
SYSTEM_INSTRUCTION = load_medical_assistant_prompt()


def build_messages(example: Dict[str, Any]) -> List[Dict[str, str]]:
    """Chat messages for one example, using the SAME MEDICAL_ASSISTANT system prompt
    run.py serves (see load_medical_assistant_prompt). Tool schemas are injected by
    the chat template (pass `tools=tools_openai_spec()` to `apply_chat_template`),
    NOT inlined here.

    `example` needs at least `question` and `image_path`.
    """
    user = f"Image Path: '{example['image_path']}'\nRequest: {example['question']}"
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user},
    ]


# ── Tool-call extraction (Qwen native <tool_call> first) ──────────────────────
_TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    """Remove Qwen3 `<think>...</think>` reasoning so it can't be mistaken for the
    tool call or an 'Answer: X' marker. Also drops a dangling unclosed `<think>` that
    a truncated completion may leave open."""
    if not text:
        return text
    body = _THINK_RE.sub("", text)
    if "<think>" in body and "</think>" not in body:
        body = body.split("<think>", 1)[0]
    return body


def _try_load(s: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _wrapped_calls(text: str) -> List[Optional[Dict[str, Any]]]:
    """Parsed JSON dicts from every <tool_call> block, last block first (models
    often reason first and emit the real call last)."""
    return [_try_load(m) for m in reversed(_TOOLCALL_RE.findall(text))]


def _bare_json(text: str) -> Optional[Dict[str, Any]]:
    """First parseable JSON object NOT in <tool_call> tags (fenced or balanced-brace)."""
    for cand in reversed(_FENCE_RE.findall(text)):
        obj = _try_load(cand)
        if obj is not None:
            return obj
    depth, start, spans = 0, -1, []
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                spans.append(text[start:i + 1])
    for cand in reversed(spans):
        obj = _try_load(cand)
        if obj is not None:
            return obj
    return None


def _shape_ok(obj: Dict[str, Any]) -> bool:
    return (isinstance(obj.get("name"), str) and obj["name"].strip() != ""
            and isinstance(obj.get("arguments"), dict))


def extract_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort parsed tool call (native <tool_call> preferred, else bare JSON)."""
    return score_json(text)[1]


# ── A1. JSON syntax reward (native tool-call format) ──────────────────────────
def score_json(text: str) -> Tuple[float, Optional[Dict[str, Any]]]:
    """Graded reward for emitting a NATIVE Qwen tool call.

        1.0  — <tool_call>{...}</tool_call> with string `name` + dict `arguments`
               (exactly what run.py's bind_tools loop parses into .tool_calls)
        0.5  — <tool_call> tags present but wrong shape, OR well-shaped JSON that is
               NOT wrapped (won't be parsed natively → capped below the wrapped score)
        0.3  — <tool_call> tags present but the JSON inside doesn't parse
        0.25 — some JSON object, wrong shape and unwrapped
        0.0  — no JSON at all

    The Qwen3 `<think>...</think>` preamble is stripped first, so a thinking model is
    graded only on the tool call it emits after reasoning. The gradient pushes the
    policy to first produce valid tool-call JSON, then to wrap it in <tool_call> tags
    for the full reward. Returns (score, parsed_or_None).
    """
    if not text:
        return 0.0, None
    text = _strip_think(text)
    wrapped = _wrapped_calls(text)
    for obj in wrapped:
        if obj is not None and _shape_ok(obj):
            return 1.0, obj
    if "<tool_call>" in text:
        for obj in wrapped:
            if obj is not None:        # parsed but wrong shape
                return 0.5, obj
        return 0.3, None               # tags present, JSON unparseable
    bare = _bare_json(text)
    if bare is not None:
        return (0.5, bare) if _shape_ok(bare) else (0.25, bare)
    return 0.0, None


# ── A2. Argument-match reward ─────────────────────────────────────────────────
_TYPE_CHECKS = {
    "str": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "str|list": lambda v: isinstance(v, (str, list)),
}


def _type_ok(value: Any, decl: str) -> bool:
    check = _TYPE_CHECKS.get(decl)
    return check(value) if check else True


def score_args(call: Optional[Dict[str, Any]], example: Dict[str, Any]) -> float:
    """Graded reward for argument correctness against the chosen tool's schema.

    Averages the available sub-checks (each in [0, 1]):
      - tool_known      : the `name` is a real tool (gate — if 0, args undefined → 0)
      - required_present: fraction of required params supplied
      - names_valid     : fraction of supplied args that are real params for the tool
      - types_ok        : fraction of supplied args whose value type matches schema
      - image_pass      : the given image_path is echoed verbatim (no labels needed)

    Note: this is FORMATTING correctness (does the call fit the schema), NOT
    clinical tool-selection correctness — picking the *right* tool for the query
    is Part B ("tool match") and is scored separately when added.
    """
    if not call or not isinstance(call.get("arguments"), dict):
        return 0.0
    name = call.get("name")
    if name not in VALID_TOOLS:
        return 0.0  # can't validate args against an unknown tool

    schema = TOOL_SCHEMAS[name]["params"]
    args = call["arguments"]
    required = [p for p, s in schema.items() if s["required"]]

    parts: List[float] = []

    # required present
    if required:
        parts.append(sum(1 for r in required if r in args) / len(required))

    # supplied-arg name validity + type validity
    if args:
        parts.append(sum(1 for k in args if k in schema) / len(args))
        typed = [(k, v) for k, v in args.items() if k in schema]
        if typed:
            parts.append(
                sum(1 for k, v in typed if _type_ok(v, schema[k]["type"])) / len(typed)
            )
    else:
        # No args at all: every required arg is missing → zero on that axis.
        parts.append(0.0)

    # image_path faithfully passed through (derivable from the example, no labels)
    gold_path = example.get("image_path")
    if gold_path is not None and "image_path" in schema:
        got = args.get("image_path")
        # accept str match or single-element list match (multi-view tools)
        ok = got == gold_path or (isinstance(got, list) and got and got[0] == gold_path)
        parts.append(1.0 if ok else 0.0)

    return sum(parts) / len(parts) if parts else 0.0


# ── B4. Tool-match reward (did the model pick the RIGHT tool?) ────────────────
def score_tool(call: Optional[Dict[str, Any]], example: Dict[str, Any]) -> Optional[float]:
    """1.0 if the called tool name matches the example's `gold_tool`, else 0.0.

    Returns None when the example carries no `gold_tool` (nothing to grade against)
    — the caller then excludes this component and renormalizes the weights.

    Distinct from `score_args`, which grades whether the call FITS the chosen
    tool's schema. This grades whether the chosen tool is the CORRECT one for the
    query, giving the reward a reason to vary across a diverse group (right tool →
    high, wrong tool → low) — the signal GRPO needs to learn tool selection.
    """
    gold = example.get("gold_tool")
    if not gold:
        return None
    name = call.get("name") if call else None
    return 1.0 if name == gold else 0.0


# ── B3. Final-answer match (multiple choice) ──────────────────────────────────
# Strict on purpose: only an explicit 'Answer: X' marker (or a lone letter) counts.
# We do NOT fall back to "any stray A–F in the text" (run.py does, for eval parity)
# because as a *reward* that invites hacking — we want the model to learn the exact
# 'Answer: X' form the orchestrator parses at the end of a turn.
_ANSWER_MARKER_RE = re.compile(r"ANSWER\s*(?:IS|:|=|-)\s*\**\s*([A-F])\b")
_LETTER_MARKER_RE = re.compile(r"LETTER\s*(?:ANSWER\s*)?(?:IS:?)\s*([A-F])\b")


def extract_answer_letter(text: str) -> Optional[str]:
    """Pull the final A–F choice from a completion (last explicit marker wins).

    The Qwen3 `<think>` preamble is stripped first so a letter the model merely
    considered while reasoning is not scored as its committed final answer.
    """
    if not text:
        return None
    cleaned = _strip_think(text).strip().upper()
    if len(cleaned) == 1 and cleaned in "ABCDEF":
        return cleaned
    for rx in (_ANSWER_MARKER_RE, _LETTER_MARKER_RE):
        m = rx.findall(cleaned)
        if m:
            return m[-1]
    return None


def score_answer(text: str, example: Dict[str, Any]) -> Optional[float]:
    """1.0 if the final letter matches the gold answer, else 0.0.

    Returns None when the example has no `gold_answer` (not a multiple-choice item) —
    the caller then excludes the answer component from the weighted average.
    """
    gold = example.get("gold_answer")
    if not gold:
        return None
    pred = extract_answer_letter(text)
    return 1.0 if (pred is not None and pred == str(gold).strip().upper()) else 0.0


# ── Combined reward ───────────────────────────────────────────────────────────
def reward_breakdown(text: str, example: Dict[str, Any],
                     weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Full per-completion reward breakdown — the place to add Part B components.

    `total` is the weighted average over the *applicable* components: json + args
    always, plus answer when the example is multiple choice. Weights are
    renormalized over whatever applies, so `total` stays in [0, 1] either way.
    """
    weights = weights or DEFAULT_WEIGHTS
    json_score, call = score_json(text)
    args_score = score_args(call, example)
    tool_score = score_tool(call, example)       # None if no gold_tool
    answer_score = score_answer(text, example)  # None if not multiple choice

    comps = [("json", json_score), ("args", args_score)]
    if tool_score is not None:
        comps.append(("tool", tool_score))
    if answer_score is not None:
        comps.append(("answer", answer_score))
    wsum = sum(weights.get(k, 0.0) for k, _ in comps)
    total = sum(weights.get(k, 0.0) * s for k, s in comps) / wsum if wsum > 0 else 0.0

    return {
        "json_score": json_score,
        "args_score": args_score,
        "tool_score": tool_score,                # None when example has no gold_tool
        "answer_score": answer_score,           # None when not multiple choice
        "total": total,
        "call": call,
        "answer_letter": extract_answer_letter(text),
        "is_valid_json": json_score >= 1.0,
        "is_known_tool": bool(call and call.get("name") in VALID_TOOLS),
    }


def compute_reward(text: str, example: Dict[str, Any],
                   weights: Optional[Dict[str, float]] = None) -> float:
    """Scalar reward in [0, 1] for one completion (used by the GRPO loop)."""
    return reward_breakdown(text, example, weights)["total"]
