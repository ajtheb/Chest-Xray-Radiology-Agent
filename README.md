# ChestXrayRadAgent

A tool-using LLM orchestrator for chest X-ray visual question answering, evaluated on
the **ChexMM** (ChestAgentBench-style) multiple-choice benchmark. An orchestrator LLM
(OpenAI / Ollama / Hyperbolic) drives a [LangGraph](https://github.com/langchain-ai/langgraph)
agent loop that reasons over chest radiographs by calling specialist vision tools —
MedGemma VQA, UniChest classification, MAIRA-2 phrase grounding, MedRAX-style report
generation, and PSPNet region segmentation — rather than answering from pixels/text alone.

## How it works

```
run.py
  └─ Agent (medical_assistant/agent/agent.py)         LangGraph ReAct-style loop:
       ├─ process_request   → orchestrator LLM turn      process ⇄ execute
       └─ execute_tools     → dispatches tool calls       until no tool_calls remain
            ├─ vqa_medgemma_assistant              medical_assistant/tools/vqa_medgemma.py
            ├─ chest_xray_classification_assistant medical_assistant/tools/classification.py
            ├─ xray_phrase_grounding_assistant      medical_assistant/tools/grounding.py
            ├─ chest_xray_report_generation_assistant medical_assistant/tools/report_generation.py
            └─ chest_xray_region_segmentation_assistant medical_assistant/tools/region_segmentation.py
```

- **Orchestrator LLM** — configurable backend (`openai`, `ollama`, or `hyperbolic`) that
  reads the question (+ optionally the image pixels), decides which tools to call, and
  must end its answer with `Answer: X` (a single letter A–F).
- **Tools** are cache-first where possible: `classification`, `report_generation`, and
  `region_segmentation` first look up the image in a precomputed CSV shipped under
  `data/ChexMM/`, and only fall back to loading the real model (UniChest / MedRAX
  baselines / torchxrayvision PSPNet) on a cache miss. `vqa_medgemma_assistant`
  (Google MedGemma) and `xray_phrase_grounding_assistant` (Microsoft MAIRA-2) always run
  live inference and load lazily on first use.
- **Vision grounding for text-only models**: vision-capable backends (e.g. OpenAI) get
  the image pixels attached directly to the prompt. Text-only backends instead get a
  forced, up-front MedGemma descriptive read of the image injected as evidence, since
  otherwise they cannot see the X-ray at all (`--force-vqa`).

## Repository layout

| Path | Contents |
|---|---|
| `run.py` | Main entrypoint — runs the orchestrator over ChexMM and evaluates MCQ accuracy. |
| `medical_assistant/agent/agent.py` | Core LangGraph `Agent` (process/execute loop, tool-call logging). |
| `medical_assistant/agent/agent_ace.py` | Experimental variant with ACE-based self-improving playbooks (requires an external `ace` package). |
| `medical_assistant/tools/` | The five LangChain `StructuredTool`s listed above. |
| `medical_assistant/prompts/system_prompts.txt` | System prompts (`MEDICAL_ASSISTANT`, `GENERAL_ASSISTANT`). |
| `medical_assistant/utils/utils.py` | Prompt-file loading helpers. |
| `data/ChexMM/` | Benchmark dataset: `metadata.jsonl` (questions/answers/image refs), `figures/`, and precomputed prediction caches for classification/report/segmentation tools. |
| `data/tool_calling/` | `train.jsonl` / `val.jsonl` tool-calling dataset for GRPO fine-tuning, built from `metadata.jsonl`. |
| `make_tool_dataset.py` | Builds `data/tool_calling/*.jsonl` from `data/ChexMM/metadata.jsonl`. |
| `tool_grpo_rewards.py` | Reward functions (syntax, argument match, tool match, answer match) for GRPO training of tool calling. |
| `results/` | One self-contained directory per experiment run, plus an append-only `experiments.csv` manifest. |
| `assets/` | Sample images used for docs/manual testing. |

## Setup

Requires **Python 3.10+**. A GPU (CUDA) is recommended for the local vision tools
(MedGemma, MAIRA-2, segmentation) but they degrade gracefully to CPU/bf16.

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root with the credentials you need:

   ```bash
   # Orchestrator backend
   OPENAI_API_KEY=sk-...
   # OPENAI_BASE_URL=https://api.openai.com/v1   # override for an OpenAI-compatible proxy
   # HYPERBOLIC_API_KEY=...                       # only if using --model-type hyperbolic

   # Required for gated HF models used by tools (MedGemma, MAIRA-2)
   HF_TOKEN=hf_...
   ```

   For **Ollama**, install and run [Ollama](https://ollama.com) locally and pull a model
   (e.g. `ollama pull llama3.2:3b`) — no API key needed.

4. (Optional) Tool-specific overrides — set only if you need non-default checkpoints/devices:

   | Variable | Purpose |
   |---|---|
   | `MEDGEMMA_MODEL`, `MEDGEMMA_QUANT`, `MEDGEMMA_DEVICE`, `MEDGEMMA_ATTN`, `MEDGEMMA_MAX_IMAGES` | MedGemma VQA tool config |
   | `MAIRA2_MODEL`, `MAIRA2_QUANT`, `MAIRA2_DEVICE` | MAIRA-2 grounding tool config |
   | `REPORT_DEVICE` | Device for the report-generation models |
   | `SEGMENTATION_DEVICE` | Device for the PSPNet segmentation model |
   | `UNICHEST_REPO`, `UNICHEST_CHECKPOINT`, `UNICHEST_BERT_PRETRAINED` | Needed only for live UniChest inference on a cache miss |

   `*_QUANT` accepts `auto` (default; 4-bit on CUDA if `bitsandbytes` is available, else
   bf16), `4bit`, `8bit`, or `none`.

## Running

The dataset (`data/ChexMM/metadata.jsonl` + `figures/`) is already included, so you can
run directly.

**Quick smoke test (OpenAI, 5 questions):**
```bash
python run.py --model-type openai --chatgpt-model gpt-4o -n 5
```

**Full run against a local Ollama model:**
```bash
python run.py --model-type ollama --ollama-model llama3.2:3b -n 20
```

**Resume an interrupted run** (skips already-completed question IDs):
```bash
python run.py --model-type openai --chatgpt-model gpt-4o --exp-name openai_gpt-4o_20260614_173753 --resume
```

Useful flags (see `python run.py --help` for the full list):

| Flag | Purpose |
|---|---|
| `--model-type {openai,ollama,hyperbolic}` | Orchestrator backend (default `openai`). |
| `-n / --limit / --max-questions N` | Run only the first N dataset rows. |
| `--attach-images {auto,yes,no}` | Attach image pixels to the orchestrator prompt (`auto`: on for OpenAI only). |
| `--force-vqa {auto,yes,no}` | Force an up-front MedGemma descriptive read (`auto`: on whenever images aren't attached). |
| `--max-iterations N` | Agent tool-call recursion limit per question (default 10). |
| `--results-root DIR` / `--exp-name NAME` | Override the experiment output location. |
| `--medgemma-quant / --maira-quant` | Override quantization (`auto`/`4bit`/`8bit`/`none`). |
| `--medgemma-device / --maira-device` | Pin each vision model to a specific GPU. |

### Output layout

Each run creates a self-contained experiment directory:

```
results/<model_type>_<model-slug>_<timestamp>/
  config.json        # full run config (model, params, dataset, tools)
  predictions.json   # per-question predictions (incremental save)
  eval.json          # overall + per-category accuracy
  logs/               # per-question tool-call traces (tool_calls_<query_id>.json)
results/experiments.csv  # append-only manifest, one row per run
```

Accuracy is reported overall and broken down by category (`Detection`,
`Classification`, `Localization`, `Comparison`, `Relationship`, `Diagnosis`,
`Characterization`).

## Building the tool-calling / GRPO dataset

```bash
python make_tool_dataset.py --metadata data/ChexMM/metadata.jsonl \
    --out-dir data/tool_calling --val-frac 0.1
```

Generates `data/tool_calling/{train,val}.jsonl`, mapping each real ChexMM MCQ to a
`vqa_medgemma_assistant` tool call with its gold arguments and answer. `tool_grpo_rewards.py`
provides the corresponding reward functions (JSON syntax, argument-schema match, tool
match, and final-answer match) for GRPO fine-tuning of tool-calling behavior.
