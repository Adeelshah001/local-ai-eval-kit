# Local AI Eval Kit

Lightweight Python evaluation scripts for testing **computer vision data quality** (PyTorch + Hugging Face) and **local LLM structured-output reliability** (OpenAI-compatible local API).

## 1. Vision Data Validation & Classification (`vision_check.py`)
Scans `sample_images/` before inference to catch bad inputs, classifies valid images with `google/vit-base-patch16-224` (PyTorch + Hugging Face `transformers`), and flags low-confidence predictions (`< 0.50`) for human review.

**Run results (14 files -> `vision_results.csv`):**
- **10 `ok`** — high-confidence predictions (e.g., `airliner` 0.996, `strawberry` 0.993, `golden retriever` 0.978).
- **2 input validation catches** — blocked `16_broken.jpg` (`flagged_corrupt`) and `17_tiny_icon.png` (`flagged_too_small`) before model inference.
- **2 confidence guardrail catches (`needs_review`)** — caught `10_sunflower.jpg` (`planetarium`, 0.146) and `12_panda.jpg` (`walking stick`, 0.486), both genuine model misclassifications.

## 2. Local LLM Structured Output Eval (`llm_eval.py`)
Sends 15 customer support tickets (`prompts.json`) to a locally hosted **Liquid LFM3 1.7B (4-bit)** model via Magnitude's OpenAI-compatible API, checking strict JSON formatting, ticket category accuracy (`bug`, `billing`, `feedback`), and latency.

**Prompt engineering finding:**
- On the initial prompt, the model passed JSON checks (`5/5`) but **answered** user questions instead of summarizing them (e.g., replying *"Yes, you can switch to yearly"* to a billing question).
- Tightening the system prompt to explicitly forbid answering and request a short triage summary eliminated hallucinated replies.

**Run results (15 prompts):**
- Valid JSON: `15/15`
- Category accuracy: `15/15`
- Latency: ~2.4s–5.2s per prompt (local GPU)

## Workflow
- Installed the Python evaluation stack (`torch`, `transformers`, `pillow`, `requests`) and prepared a 14-file test set in `sample_images/` (12 real-world photos plus `16_broken.jpg` and `17_tiny_icon.png`).
- Built and ran `vision_check.py` with PyTorch and Hugging Face's `google/vit-base-patch16-224` Vision Transformer to validate inputs, classify images, and export `vision_results.csv`.
- Added a `< 0.50` confidence guardrail (`needs_review`) to `vision_check.py`, catching both bad inputs and 2 genuine model misclassifications (`10_sunflower.jpg` and `12_panda.jpg`) for a `10 ok, 4 flagged` run.
- Connected `llm_eval.py` to a locally hosted **Liquid LFM3 1.7B (4-bit)** model via Magnitude's OpenAI-compatible API (`127.0.0.1:10100`) and ran an initial 5-prompt structured JSON test (`5/5` valid JSON).
- Identified a prompt-following failure where the model answered customer questions instead of summarizing them, and tightened the system prompt in `llm_eval.py` to fix it.
- Expanded `prompts.json` to 15 labeled support tickets and added category-accuracy scoring to `llm_eval.py`, achieving `15/15` valid JSON and `15/15` category accuracy.

## Quick Start
```bash
pip install torch transformers pillow requests
python vision_check.py
python llm_eval.py
```