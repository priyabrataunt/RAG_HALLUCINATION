"""
Generate hallucination_table.csv with PROPER NER extraction using spaCy.
Fixes issues with regex-based entity extraction.
"""
import os, json
import numpy as np
import pandas as pd
import spacy
from collections import Counter
from datasets import load_dataset

print("Loading spaCy NER model...")
nlp = spacy.load("en_core_web_sm")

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

print(f"  {df['error'].sum()} error samples identified.\n")

# ── NER-based entity extraction and classification ─────────────────────────
def extract_entities_with_ner(text):
    """
    Extract named entities using spaCy NER.
    Returns: list of tuples [(entity_text, entity_label), ...]
    """
    if not text or pd.isna(text):
        return []
    
    doc = nlp(str(text).strip())
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    
    # Filter out pronouns and articles that might slip through
    filtered = []
    stop_words = {'the', 'a', 'an', 'this', 'that', 'these', 'those',
                  'he', 'she', 'it', 'they', 'we', 'i', 'you',
                  'his', 'her', 'its', 'their', 'my', 'your'}
    
    for ent_text, ent_label in entities:
        if ent_text.lower() not in stop_words:
            filtered.append((ent_text, ent_label))
    
    return filtered

def classify_entity_type(ent_label):
    """
    Map spaCy entity labels to simplified categories.
    """
    label_mapping = {
        'PERSON': 'Person',
        'ORG': 'Org',
        'GPE': 'Location',      # Countries, cities, states
        'LOC': 'Location',      # Non-GPE locations
        'FAC': 'Location',      # Facilities
        'DATE': 'Date',
        'TIME': 'Date',
        'CARDINAL': 'Number',   # Numerals that don't fall under other types
        'MONEY': 'Number',
        'PERCENT': 'Number',
        'QUANTITY': 'Number',
        'ORDINAL': 'Number',
    }
    return label_mapping.get(ent_label, 'Other')

def extract_primary_entity(text):
    """
    Extract the first meaningful named entity from text.
    Returns: (entity_text, entity_type) or (text[:50], 'Other')
    """
    entities = extract_entities_with_ner(text)
    
    if entities:
        # Return the first entity found
        ent_text, ent_label = entities[0]
        ent_type = classify_entity_type(ent_label)
        return ent_text, ent_type
    else:
        # No entities found - return first 50 chars or full text
        clean_text = str(text).strip()
        return (clean_text[:50] if len(clean_text) > 50 else clean_text), 'Other'

def norm_label(lt):
    s = str(lt).lower()
    if "conflict" in s: return "Conflict"
    if "baseless" in s or "introduction" in s: return "Baseless"
    return lt

def norm_task(t):
    s = str(t).lower()
    if "data" in s: return "Data-to-text"
    if "summary" in s or "summar" in s: return "Summary"
    if "qa" in s or "question" in s: return "QA"
    return t

def norm_model(m):
    s = str(m).lower()
    if "gpt-4" in s: return "GPT-4"
    if "gpt-3.5" in s: return "GPT-3.5"
    if "llama-2-70" in s: return "LLaMA-2-70B"
    if "llama-2-13" in s: return "LLaMA-2-13B"
    if "llama-2-7" in s: return "LLaMA-2-7B"
    if "mistral" in s: return "Mistral-7B"
    return m

# ── Build one row per hallucinated span ────────────────────────────────────
print("Processing hallucinated spans with NER...")
records = []
processed = 0

for idx, row in df[df['error'] == 1].iterrows():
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
        
        # Extract primary entity using NER
        extracted_ent, entity_type = extract_primary_entity(text)
        
        records.append({
            "Original_ID": row["id"],
            "Task_Type": norm_task(row.get("task_type", "")),
            "Model_Name": norm_model(row.get("model", "")),
            "Hallucinated_String": text,
            "Hallucination_Type": norm_label(span.get("label_type", "")),
            "Extracted_Entity": extracted_ent,
            "Entity_Type": entity_type,
        })
    
    processed += 1
    if processed % 100 == 0:
        print(f"  Processed {processed} error samples...")

df_csv = pd.DataFrame(records)
df_csv.to_csv(OUT_PATH, index=False)

print(f"\n✅  Saved → {OUT_PATH}")
print(f"   {len(df_csv)} rows  ×  {len(df_csv.columns)} columns")
print(f"   From {processed} error samples with hallucinations")
print("\n" + "="*70)
print("DISTRIBUTION SUMMARY")
print("="*70)
print("\nHallucination_Type:\n", df_csv["Hallucination_Type"].value_counts().to_string())
print("\nTask_Type:\n", df_csv["Task_Type"].value_counts().to_string())
print("\nModel_Name:\n", df_csv["Model_Name"].value_counts().to_string())
print("\nEntity_Type (NER-based):\n", df_csv["Entity_Type"].value_counts().to_string())
print("\n" + "="*70)
