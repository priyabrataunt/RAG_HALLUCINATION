"""
Generate hallucination_table.csv from the RAGTruth-processed dataset.
Saves the file directly into the project folder.
"""
import os, re, json
import numpy as np
import pandas as pd
from collections import Counter
from datasets import load_dataset

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "hallucination_table.csv")

# ── Load dataset ────────────────────────────────────────────────────────────
print("Loading wandb/RAGTruth-processed …")
ds = load_dataset("wandb/RAGTruth-processed")
df = ds["train"].to_pandas()
print(f"  {len(df)} rows loaded.")

# ── Build error flag ────────────────────────────────────────────────────────
df["error"] = (
    df["hallucination_labels_processed"].apply(lambda x: x["baseless_info"]) |
    df["hallucination_labels_processed"].apply(lambda x: x["evident_conflict"])
).astype(int)

df["context_len"] = df["context"].str.len()
df["output_len"]  = df["output"].fillna("").astype(str).str.len()
df["context_quintile"] = pd.qcut(df["context_len"], 5, duplicates="drop", labels=False)

# ── Stratified sample: 50 errors + 50 non-errors ───────────────────────────
np.random.seed(42)
df_sample = pd.concat([
    df[df["error"] == 1].sample(n=50, random_state=42),
    df[df["error"] == 0].sample(n=50, random_state=42),
], ignore_index=True)
df_sample["sample_id"] = range(1, len(df_sample) + 1)
print(f"  Sample: {df_sample['error'].sum()} errors / {(df_sample['error']==0).sum()} non-errors")

# ── Entity-type classifier ──────────────────────────────────────────────────
DATE_RE   = re.compile(
    r"(?:\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},?\s+\d{4}\b)", re.I)
NUM_RE    = re.compile(r"^\$?[\d,]+(?:\.\d+)?%?$")
ORG_KW    = {"Inc","Corp","Co","Ltd","LLC","University","College","Hospital",
             "Bank","Company","Group","Association","Foundation","Institute",
             "Organization","Government","Department","Agency","Committee"}
LOC_KW    = {"City","County","State","Province","Country","Republic","Island",
             "River","Lake","Mountain","Region","District","Street","Avenue",
             "Road","Park","Plaza","Center","Centre","Bay","Gulf","Ocean","Sea"}
PERSON_RE = re.compile(r"^[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}$")

def classify_entity(text):
    t = text.strip()
    if DATE_RE.search(t):                            return "Date"
    if NUM_RE.match(t):                              return "Number"
    if any(k in t for k in ORG_KW):                 return "Org"
    if any(k in t for k in LOC_KW):                 return "Location"
    if PERSON_RE.match(t) and len(t.split()) <= 3:  return "Person"
    if all(tok[0].isupper() for tok in t.split() if tok): return "Person"
    return "Other"

def extract_entity(text):
    m = re.search(r"\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)\b", text)
    return m.group(1) if m else ""

def norm_label(lt):
    s = lt.lower()
    if "conflict"    in s: return "Conflict"
    if "baseless"    in s: return "Baseless"
    if "introduction"in s: return "Baseless"
    return lt

def norm_task(t):
    s = str(t).lower()
    if "data"    in s: return "Data-to-text"
    if "summary" in s or "summar" in s: return "Summary"
    if "qa"      in s or "question" in s: return "QA"
    return t

def norm_model(m):
    s = str(m).lower()
    if "gpt-4"      in s: return "GPT-4"
    if "gpt-3.5"    in s: return "GPT-3.5"
    if "llama-2-70" in s: return "LLaMA-2-70B"
    if "llama-2-13" in s: return "LLaMA-2-13B"
    if "llama-2-7"  in s: return "LLaMA-2-7B"
    if "mistral"    in s: return "Mistral-7B"
    return m

# ── Build one row per hallucinated span ────────────────────────────────────
records = []
for _, row in df[df['error'] == 1].iterrows():
    raw = row["hallucination_labels"]
    try:
        spans = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        spans = []
    if not spans:
        continue
    for span in spans:
        text = span.get("text", "").strip()
        if not text:
            continue
        ent   = extract_entity(text)
        records.append({
            "Original_ID"        : row["id"],
            "Task_Type"          : norm_task(row.get("task_type", "")),
            "Model_Name"         : norm_model(row.get("model", "")),
            "Hallucinated_String": text,
            "Hallucination_Type" : norm_label(span.get("label_type", "")),
            "Extracted_Entity"   : ent,
            "Entity_Type"        : classify_entity(ent if ent else text),
        })

df_csv = pd.DataFrame(records)
df_csv.to_csv(OUT_PATH, index=False)

print(f"\n✅  Saved → {OUT_PATH}")
print(f"   {len(df_csv)} rows  ×  {len(df_csv.columns)} columns")
print("\nHallucination_Type:\n", df_csv["Hallucination_Type"].value_counts().to_string())
print("\nTask_Type:\n",          df_csv["Task_Type"].value_counts().to_string())
print("\nModel_Name:\n",         df_csv["Model_Name"].value_counts().to_string())
print("\nEntity_Type:\n",        df_csv["Entity_Type"].value_counts().to_string())
