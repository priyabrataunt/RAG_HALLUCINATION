# RAG Hallucination Analysis

A comprehensive research project analyzing hallucination patterns in Retrieval-Augmented Generation (RAG) systems across multiple Large Language Models (LLMs).

## 📊 Project Overview

This project investigates hallucination behaviors in RAG systems using the **RAGTruth-processed** dataset from Weights & Biases. The study examines 15,090 samples across 6 different LLMs (Mistral, Llama-7B/13B/70B, GPT-3.5/4) to identify patterns, quantify error rates, and provide actionable recommendations for reducing hallucinations.

### Key Findings

- **Baseline Hallucination Rate**: 44.54% (6,717 errors out of 15,090 samples)
- **GPT Models**: 14.3% error rate (5,030 samples)
- **Non-GPT Models**: 59.7% error rate (10,060 samples)
- **Performance Gap**: 45.4 percentage points between GPT and non-GPT models

## 🔬 Experiments

The project implements **5 comprehensive experiments** to analyze hallucination patterns:

### 1. Context Window Ablation
Quantifies how performance degrades with increasing context length by truncating contexts to 500, 1000, 2000, 4000, and full length.

### 2. Model Architecture Comparison
Comparative analysis of hallucination rates across different model families (GPT vs. non-GPT).

### 3. Entity Type Analysis
Identifies which types of entities (Person, Organization, Location, Date, Number, etc.) are most prone to hallucination.

### 4. Task Type Analysis
Examines hallucination patterns across different task types in the dataset.

### 5. Context-Output Interaction
Analyzes the relationship between context length and output length with hallucination rates.

## 🗂️ Project Structure

```
RAG_HalluCination/
│
├── README.md                              # This file
├── .gitignore                             # Git ignore configuration
├── requirements.txt                       # Python dependencies (if present)
│
├── run_experiments.py                     # Main experiment runner
├── generate_hallucination_csv.py          # Generate hallucination dataset
├── generate_hallucination_csv_with_ner.py # Generate with Named Entity Recognition
├── generate_entity_analysis.py            # Aggregate entity-level analysis
│
├── hallucination_table.csv                # Generated hallucination data
│
├── RAGTruth.ipynb                         # Main analysis notebook
├── error_analysis.ipynb                   # Error pattern analysis
│
└── Result Files/                          # Experiment results and reports
    ├── EXPERIMENT_RESULTS_SUMMARY.md      # Comprehensive results summary
    ├── ANALYSIS_REPORT.md                 # Detailed analysis report
    ├── ANALYSIS_RESULTS_SUMMARY.txt       # Text summary
    └── ANALYSIS_REFERENCES.md             # References and citations
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)

### Installation

1. **Clone the repository** (or navigate to the project directory)
   ```bash
   cd RAG_HalluCination
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   # or
   .venv\Scripts\activate  # On Windows
   ```

3. **Install required packages**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn datasets transformers
   ```

### Usage

#### 1. Generate Hallucination Dataset

Create the hallucination table from the RAGTruth-processed dataset:

```bash
python generate_hallucination_csv.py
```

This will:
- Load the wandb/RAGTruth-processed dataset
- Extract 50 error samples + 50 non-error samples (stratified)
- Generate `hallucination_table.csv`

#### 2. Generate with Named Entity Recognition (Optional)

For enhanced entity detection using NER:

```bash
python generate_hallucination_csv_with_ner.py
```

#### 3. Run All Experiments

Execute all 5 experiments:

```bash
python run_experiments.py
```

This will:
- Load the dataset
- Run Context Window Ablation
- Run Model Comparison Analysis
- Run Entity Type Analysis
- Run Task Type Analysis
- Run Context-Output Interaction Analysis
- Generate visualizations
- Output summary statistics

#### 4. Generate Entity Analysis

Aggregate and analyze hallucinations by entity type:

```bash
python generate_entity_analysis.py
```

Outputs:
- `entity_analysis_overall.csv` - Overall entity distribution
- `entity_analysis_by_model.csv` - Entity types per model
- `entity_analysis_by_task.csv` - Entity types per task

#### 5. Interactive Analysis

Open and run the Jupyter notebooks for interactive exploration:

```bash
jupyter notebook RAGTruth.ipynb
# or
jupyter notebook error_analysis.ipynb
```

## 📈 Dataset Information

**Source**: [wandb/RAGTruth-processed](https://huggingface.co/datasets/wandb/RAGTruth-processed)

**Size**: 15,090 samples

**Models Included**:
- GPT-3.5-turbo
- GPT-4
- Mistral
- Llama-7B
- Llama-13B
- Llama-70B

**Labels**: Each sample includes:
- `baseless_info`: Information not grounded in context
- `evident_conflict`: Output contradicts the provided context
- `context`: Retrieved context passage
- `output`: Model-generated response
- `model`: Model identifier
- Task metadata

## 📊 Key Results Summary

### Model Performance Comparison

| Model Category | Error Rate | Accuracy |
|---------------|-----------|----------|
| GPT Models    | 14.3%     | 85.7%    |
| Non-GPT Models| 59.7%     | 40.3%    |

### Entity Type Vulnerability

Entity types are classified and analyzed for hallucination frequency:
- **PERSON**: Named individuals
- **ORG**: Organizations, companies, institutions
- **LOC**: Locations, cities, countries
- **DATE**: Temporal references
- **NUMBER**: Numeric values
- **EVENT**: Historical or notable events
- **PRODUCT**: Product names
- **OTHER**: Miscellaneous entities

## 🔍 Analysis Features

- **Stratified Sampling**: Ensures balanced representation of error/non-error cases
- **Context Quintile Analysis**: Examines performance across context length distributions
- **Entity Classification**: Rule-based entity type detection
- **Visual Analytics**: Comprehensive matplotlib/seaborn visualizations
- **Statistical Testing**: Quantifies significance of findings

## 📝 Citations

If you use this analysis or methodology in your research, please cite:

```bibtex
@article{ragtruth2024,
  title={RAGTruth: A Hallucination Corpus for Retrieval-Augmented Generation},
  author={Authors},
  year={2024},
  publisher={Weights & Biases}
}
```

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check issues page if you want to contribute.

## 📧 Contact

For questions or collaboration opportunities, please reach out via GitHub issues.

## 📄 License

This project is available for research and educational purposes.

---

**Last Updated**: March 2026
