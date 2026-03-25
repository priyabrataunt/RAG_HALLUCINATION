# Plan: RAG Hallucination Research -- Causal Analysis, Reproduction & Publication Pipeline

## Context

You have a well-developed analysis of the **RAGTruth dataset** (15,090 samples, 6 LLMs) with strong findings: GPT models hallucinate at 14.3% vs LLaMA 57% vs Mistral 67.7%, temperature effects are opposite across model families, and output length is the universal hallucination predictor. The goal now is to (1) investigate *why* hallucination occurs at a mechanistic level (priority), (2) reproduce results by running LLaMA/Mistral on Kaggle, (3) merge RAGTruth with HalluRAG/HaluBench for cross-dataset validation, and (4) package everything for publication (conference-quality rigor).

### Key Decisions
- **Compute**: Kaggle (2x T4 16GB, 30GB RAM, 30 hrs/week) + M3 MacBook for light work
- **Cross-dataset**: HalluRAG (GitHub, 19.7K sentences, internal states) + HaluBench (HuggingFace, ~15K, multi-domain) -- both researched below
- **Venue**: Conference-quality rigor, flexible submission target
- **Priority**: Causal analysis FIRST (WHY hallucination occurs), then reproduction, then cross-dataset

---

## Step 1: Causal Analysis -- WHY Hallucination Occurs (START HERE)

This is the **core novel contribution**. Implement on Kaggle notebooks with T4 GPU.

### 1A. Token-Level Confidence Analysis
**File**: `src/analysis/causal_analysis.py` + Kaggle notebook

- Load LLaMA-2-7B / Mistral-7B on Kaggle T4 (4-bit quantization via `bitsandbytes`)
- For each sample in RAGTruth, feed the context+query and the known output
- Capture **token-level logprobs** using teacher-forcing (feed ground truth output, read logprobs)
- Compute per-token: entropy, top-1 probability, probability gap (P1 - P2)
- **Key comparison**: Mean entropy at hallucinated spans vs non-hallucinated spans
- Hypothesis: Hallucinated tokens show higher entropy (model uncertainty)
- Statistical test: Mann-Whitney U test + Cohen's d effect size
- **This avoids regenerating outputs** -- teacher-forcing on existing outputs is fast (~5 min for 2500 samples)

### 1B. Attention Pattern Analysis
**File**: `src/analysis/causal_analysis.py`

- Same Kaggle setup, `output_attentions=True`
- Segment input into: [instruction | context | query | generated_tokens]
- For each generated token, compute **context attention ratio**: fraction of attention to context tokens
- Compare ratio for hallucinated vs non-hallucinated tokens
- Hypothesis: Hallucinated tokens attend LESS to context (using parametric memory instead)
- **Memory constraint**: Process 1 sample at a time, extract last 4 layers only
- Visualize: Attention heatmaps for cherry-picked hallucination examples

### 1C. Context Relevance & NLI Scoring
**File**: `src/analysis/causal_analysis.py`

- **BERTScore(context, output)**: How grounded is the output in context? (use `bert-score` library)
- **NLI entailment**: Use `cross-encoder/nli-deberta-v3-base` (small, runs on T4)
  - Score each output sentence against context: entailment / neutral / contradiction
  - Contradiction score = hallucination signal
- Correlate relevance scores with known hallucination labels
- This runs on ALL 15,090 samples (NLI is fast, ~30 min total)

### 1D. Entity Grounding Analysis
**File**: `src/analysis/causal_analysis.py` (extends existing `generate_entity_analysis.py`)

- Extract entities from BOTH context AND output using spaCy NER (existing code)
- **Grounding ratio** = |output_entities ∩ context_entities| / |output_entities|
- Hypothesis: Lower grounding ratio → more hallucination
- Break down by entity type: Are dates/numbers more likely to be ungrounded than organizations?
- This runs locally on M3 (no GPU needed, spaCy is CPU)

### 1E. Internal States Analysis (Leveraging HalluRAG)
**File**: `src/analysis/internal_states.py`

- HalluRAG dataset provides **pre-extracted internal states** (layer embeddings, activations) for LLaMA-2-7B/13B and Mistral-7B
- Train a simple probe (logistic regression / small MLP) on internal states → hallucination label
- Identify which layers are most predictive of hallucination
- This is a unique angle: combining RAGTruth's hallucination taxonomy with HalluRAG's internal states
- No GPU needed for probe training -- just load the pre-extracted states

---

## Step 2: Reproduction Pipeline (LLaMA & Mistral on Kaggle)

### Hardware: Kaggle T4 GPU
| Model | Feasibility on Kaggle T4 | Quantization | VRAM |
|-------|-------------------------|-------------|------|
| LLaMA-2-7B | Comfortable | 4-bit (bitsandbytes) | ~5GB |
| Mistral-7B | Comfortable | 4-bit (bitsandbytes) | ~5GB |
| LLaMA-2-13B | Feasible | 4-bit (bitsandbytes) | ~8GB |
| LLaMA-2-70B | Skip | Too large for T4 | ~35GB |

### Subsampling Strategy
- **300 samples per model** (stratified by task_type + temperature)
- Statistically sufficient (power > 0.95 for detecting 10pp difference)
- ~2-3 hours per model on T4 (within Kaggle session limits)

### Steps
1. **Reconstruct prompts** using exact chat templates:
   - LLaMA-2: `[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{context}\n{query} [/INST]`
   - Mistral: `[INST] {context}\n{query} [/INST]`
2. **Generate at same temperature** as recorded in dataset
3. **Capture logprobs** during generation (reuse for Step 1A)
4. **Compare outputs**: ROUGE-1/2/L, BERTScore, hallucination rate
5. **Apply NLI-based hallucination detection** on reproduced outputs
6. **Report**: Paired Wilcoxon test for rate differences

### Key Files
- `src/models/model_loader.py` -- Load with bitsandbytes 4-bit on Kaggle
- `src/models/prompt_templates.py` -- Chat templates per model
- `src/models/inference.py` -- Generation with logprob + attention capture
- `scripts/01_reproduce_responses.py` -- Main reproduction script
- `scripts/02_compare_outputs.py` -- Comparison metrics

---

## Step 3: Cross-Dataset Integration

### 3A. HalluRAG Dataset
- **Source**: GitHub (https://github.com/F4biian/HalluRAG), 11.1GB, NOT on HuggingFace
- **Paper**: arXiv:2412.17056 (Dec 2024)
- **Size**: 19,731 annotated sentences
- **Models**: LLaMA-2-7B, LLaMA-2-13B, Mistral-7B (each in unquant, float8, int8, int4)
- **Labels**: GPT-4o auto-labeled (conflicting, grounded, has_factual_info, no_clear_answer; F1=96%)
- **Unique value**: Pre-extracted internal states (layer embeddings, activations, token probs, entropy)
- **Caveat**: Their own paper shows poor cross-dataset generalization with RAGTruth
- **Use case**: Internal states analysis (Step 1E), NOT direct label comparison

### 3B. HaluBench (Recommended for cross-dataset validation)
- **Source**: HuggingFace (`PatronusAI/HaluBench`), easy to load
- **Size**: ~15,000 samples
- **Columns**: id, passage, question, answer, label (PASS/FAIL), source_ds
- **Sources**: FinanceBench, COVID-QA, PubMedQA, DROP, **includes RAGTruth itself**
- **Taxonomy**: Binary (PASS/FAIL)
- **Use case**: Cross-dataset validation -- do our findings generalize?

### 3C. HaluEval (Optional, for breadth)
- **Source**: HuggingFace (`flowaicom/HaluEval`)
- **Size**: 35,000 samples (QA, dialogue, summarization)
- **Caveat**: Synthetic hallucinations (ChatGPT-generated), not naturally occurring

### Unified Schema
```python
{
    "sample_id": str,           # "ragtruth_123" / "hallurag_456" / "halubench_789"
    "source_dataset": str,      # "RAGTruth" / "HalluRAG" / "HaluBench"
    "context": str,
    "query": str,
    "output": str,
    "model": str,               # Normalized
    "model_family": str,        # "GPT", "LLaMA", "Mistral"
    "model_size": str,
    "temperature": float,       # null if unavailable
    "task_type": str,           # Normalized
    "has_hallucination": bool,  # Unified binary label
    "hallucination_type": str,  # "baseless", "conflict", "none" (mapped from each dataset)
    "context_length": int,
    "output_length": int,
}
```

### Cross-Dataset Validation Analysis
- Do model-family hallucination patterns replicate?
- Is output-length effect universal?
- Fisher's exact test for rate differences, controlling for model
- Meta-analysis across datasets for effect sizes

---

## Step 4: Project Restructuring

Reorganize into publication-ready package:

```
RAG_HalluCination/
├── configs/
│   ├── model_configs.yaml
│   ├── dataset_configs.yaml
│   └── experiment_configs.yaml
├── src/
│   ├── data/
│   │   ├── ragtruth_loader.py        # Refactored from existing code
│   │   ├── hallurag_loader.py        # New
│   │   ├── halubench_loader.py       # New
│   │   ├── unified_schema.py         # Merge all datasets
│   │   └── splits.py                 # Stratified train/val/test
│   ├── models/
│   │   ├── model_loader.py           # bitsandbytes (Kaggle) or mlx-lm (local)
│   │   ├── inference.py              # Generation with logprob + attention
│   │   └── prompt_templates.py       # Per-model chat templates
│   ├── analysis/
│   │   ├── causal_analysis.py        # Token confidence, attention, NLI, grounding
│   │   ├── internal_states.py        # HalluRAG internal state probing
│   │   ├── reproduction.py           # Compare generated vs dataset outputs
│   │   ├── entity_analysis.py        # Refactored from existing
│   │   └── statistical_tests.py      # CIs, bootstrap, Bonferroni
│   ├── evaluation/
│   │   ├── metrics.py                # ROUGE, BLEU, BERTScore, hallucination rate
│   │   ├── cross_validation.py       # K-fold stratified CV
│   │   └── ablation.py              # Structured ablation studies
│   └── visualization/
│       ├── publication_plots.py      # LaTeX-ready figures
│       └── tables.py                 # LaTeX tables (booktabs)
├── scripts/
│   ├── 01_reproduce_responses.py
│   ├── 02_compare_outputs.py
│   ├── 03_load_hallurag.py
│   ├── 04_load_halubench.py
│   ├── 05_merge_datasets.py
│   ├── 06_causal_analysis.py
│   ├── 07_full_pipeline.py
│   └── 08_generate_paper_assets.py
├── notebooks/
│   ├── RAGTruth.ipynb                # Existing
│   ├── error_analysis.ipynb          # Existing
│   ├── causal_analysis.ipynb         # New: WHY analysis
│   ├── reproduction_analysis.ipynb   # New: reproduction results
│   └── cross_dataset_analysis.ipynb  # New: multi-dataset
├── data/{raw,processed,generated}/
├── results/{figures,tables,reports}/
├── paper/
│   ├── main.tex
│   └── references.bib
└── tests/
```

**Key files to refactor from:**
- `run_experiments.py` -- data loading, feature engineering, 5 experiments
- `generate_hallucination_csv_with_ner.py` -- NER entity extraction
- `generate_entity_analysis.py` -- entity aggregation framework

---

## Step 5: Publication Polish

### Statistical Rigor
- **95% CIs** on all metrics (bootstrap, 1000 iterations)
- **Effect sizes**: Cohen's d / odds ratios with CIs
- **Bonferroni correction** for pairwise model comparisons
- **Stratified 60/20/20 splits** by model + task + label
- **5-fold stratified CV** for hallucination prediction

### Ablation Studies
- Full model: `error ~ model + context_len + output_len + temperature + task_type`
- Remove one factor at a time → report delta-AUC and delta-Pseudo-R²
- Feature importance ranking

### Baseline Comparisons
1. Random baseline (predict at base rate)
2. Length-only baseline (output_length predictor)
3. NLI-based hallucination detection (`nli-deberta-v3-base`)
4. Token entropy threshold (from our causal analysis)

### Paper Structure
```
1. Introduction — Problem, gap, 4 contributions
2. Related Work — RAG hallucination, detection, attention/confidence analysis
3. Datasets
   3.1 RAGTruth (15,090 samples, 6 models, span-level human labels)
   3.2 HalluRAG (19,731 sentences, internal states, 3 models)
   3.3 HaluBench (15,000 samples, multi-domain, binary labels)
   3.4 Unified Schema & Merging
4. Methodology
   4.1 Causal Analysis (confidence, attention, NLI, entity grounding)
   4.2 Internal State Probing
   4.3 Reproduction Pipeline
   4.4 Statistical Framework
5. Results
   5.1 WHY Models Hallucinate (THE key section)
       - Token entropy is significantly higher at hallucinated spans
       - Attention to context drops before hallucination
       - Entity grounding ratio predicts hallucination type
   5.2 Internal State Probing (which layers predict hallucination?)
   5.3 Cross-Model Patterns (opposite temperature effects, etc.)
   5.4 Reproduction Fidelity
   5.5 Cross-Dataset Validation
   5.6 Ablation Studies
6. Discussion
   - Why temperature effects differ across families
   - Why GPT-3.5-turbo uniquely benefits from longer context
   - Practical implications for RAG system design
   - Limitations
7. Conclusion
```

### Novel Contributions
1. **Mechanistic evidence**: Token confidence + attention patterns explain WHY hallucination occurs
2. **Opposite temperature effects**: Challenges universal mitigation strategies
3. **Internal state probing**: Which layers predict hallucination (combining RAGTruth labels + HalluRAG states)
4. **Cross-dataset validation**: Findings generalize across 3 datasets (~50K total samples)
5. **Open-source reproduction**: Independent verification of RAGTruth patterns

---

## Implementation Order (Priority-First)

| Order | What | Where | Time Estimate |
|-------|------|-------|---------------|
| **1** | Causal analysis: token confidence (1A) | Kaggle T4 | 1-2 days |
| **2** | Causal analysis: attention patterns (1B) | Kaggle T4 | 1-2 days |
| **3** | Causal analysis: NLI + BERTScore (1C) | Kaggle T4 | 1 day |
| **4** | Entity grounding analysis (1D) | Local M3 | 1 day |
| **5** | Download & explore HalluRAG (3A) | Local | 1 day |
| **6** | Internal states probing (1E) | Local or Kaggle | 2 days |
| **7** | Reproduction: LLaMA-7B + Mistral-7B (Step 2) | Kaggle T4 | 2-3 days |
| **8** | Load HaluBench + merge datasets (3B) | Local | 1 day |
| **9** | Cross-dataset validation (3C) | Local | 2 days |
| **10** | Project restructuring (Step 4) | Local | 1 day |
| **11** | Statistical polish + ablation (Step 5) | Local | 3-4 days |
| **12** | Paper writing + figures | Local | 1-2 weeks |

---

## Dependencies

```
# GPU inference (Kaggle)
transformers>=4.35.0
bitsandbytes>=0.41.0
accelerate>=0.24.0
sentencepiece
safetensors

# Local inference (M3, optional)
mlx-lm>=0.10.0

# Evaluation
rouge-score
bert-score
sentence-transformers

# NLI
# (loaded via transformers -- cross-encoder/nli-deberta-v3-base)

# Statistics
statsmodels
scipy
scikit-learn

# Existing
datasets, pandas, numpy, matplotlib, seaborn, spacy, tqdm
```

---

## Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| Kaggle 30 hr/week GPU limit | Teacher-forcing for logprobs is fast (~5 min/model); generation only for 300 subsample |
| HalluRAG 11GB download | Download on good connection; only need internal states subset (~2-3GB) |
| Attention extraction OOM on T4 | Process 1 sample at a time, last 4 layers only, clear cache between samples |
| Cross-dataset label incompatibility | Unified binary label (hallucinated/not); fine-grained types only within same dataset |
| Reproduced outputs diverge from dataset | Expected; frame as "best-effort prompt reconstruction", report divergence quantitatively |
| HalluRAG cross-dataset generalization poor | Use for internal states analysis (unique angle), not direct label transfer |

---

## Verification Plan

1. **Causal**: Mann-Whitney U test p < 0.05 for token entropy difference (hallucinated vs not)
2. **Attention**: Significant difference in context attention ratio at hallucinated spans
3. **Reproduction**: ROUGE-L > 0.3 and hallucination rate within ±10pp of dataset baseline
4. **Cross-dataset**: Same directional effects (coefficient signs) across datasets
5. **End-to-end**: `scripts/07_full_pipeline.py` runs from raw data to final figures
