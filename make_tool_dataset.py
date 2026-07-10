"""
Build a tool-calling dataset for GRPO from the real ChexMM chest X-ray data.

Every row in data/ChexMM/metadata.jsonl is a real multiple-choice VQA question
(image, question, A-F answer) — there is no genuine classification/grounding/
report/segmentation task in the source data, so every example here maps to
`vqa_medgemma_assistant` with the question and answer taken verbatim from the
metadata. No synthetic/templated questions are generated.

Source: data/ChexMM/metadata.jsonl  (real image paths + real MCQ questions).

Output (JSONL, one example per line):
    data/tool_calling/train.jsonl
    data/tool_calling/val.jsonl

Each line:
    {
      "query_id": "...",
      "question": "<verbatim MCQ question from metadata>",
      "image_path": "figures/11583/figure_1.jpg",
      "gold_tool": "vqa_medgemma_assistant",
      "gold_args": {"image_path": "...", "question": "...", "mode": "multiple_choice"},
      "gold_answer": "B"
    }

Usage:
    python make_tool_dataset.py --metadata data/ChexMM/metadata.jsonl \
        --out-dir data/tool_calling --val-frac 0.1
"""

import os
import json
import random
import argparse


def _vqa_example(item, idx):
    """Use the real MCQ question verbatim → VQA in multiple-choice mode.

    These carry `gold_answer` (the real A–F letter from metadata), so the
    final-answer reward (Part B3) applies to them.
    """
    return {
        "question": item["question"],
        "gold_tool": "vqa_medgemma_assistant",
        "gold_args_extra": {"question": item["question"], "mode": "multiple_choice"},
        "gold_answer": (item.get("answer") or "").strip().upper() or None,
    }


def first_image_path(item):
    """ChexMM rows store images as a flat list of dataset-relative paths."""
    raw = item.get("images", [])
    if raw and isinstance(raw[0], str):
        return raw[0]
    if raw and isinstance(raw[0], dict):
        for fig in raw:
            for sub in fig.get("subfigures", []):
                if sub.get("local_path"):
                    return sub["local_path"]
    return None


def build_examples(metadata_path):
    examples = []
    with open(metadata_path) as f:
        items = [json.loads(l) for l in f if l.strip()]

    for idx, item in enumerate(items):
        img = first_image_path(item)
        if not img:
            continue
        tmpl = _vqa_example(item, idx)
        gold_args = {"image_path": img, **tmpl["gold_args_extra"]}
        ex = {
            "query_id": str(item.get("question_id", item.get("case_id", idx))),
            "question": tmpl["question"],
            "image_path": img,
            "gold_tool": tmpl["gold_tool"],
            "gold_args": gold_args,
        }
        # Only multiple-choice (VQA) examples carry a gold A–F letter (Part B3).
        if tmpl.get("gold_answer"):
            ex["gold_answer"] = tmpl["gold_answer"]
        examples.append(ex)
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/ChexMM/metadata.jsonl")
    ap.add_argument("--out-dir", default="data/tool_calling")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    examples = build_examples(args.metadata)
    random.Random(args.seed).shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_frac))
    val, train = examples[:n_val], examples[n_val:]

    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"  wrote {len(rows):5d} examples → {path}")

    # Tool balance report.
    from collections import Counter
    c = Counter(e["gold_tool"] for e in examples)
    print("\nTool balance:")
    for tool, n in c.most_common():
        print(f"  {tool:42s} {n}")
    print(f"\nTotal: {len(examples)} examples")


if __name__ == "__main__":
    main()
