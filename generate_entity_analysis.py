"""
Generate Entity Analysis Table (CSV 2) from hallucination_table.csv
Aggregates hallucinations by entity type, model, and task type to uncover research insights.
"""
import os
import pandas as pd
import numpy as np

# ── Load hallucination table ───────────────────────────────────────────────
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_PATH, "hallucination_table.csv")

print("Loading hallucination_table.csv ...")
df = pd.read_csv(INPUT_CSV)
print(f"  {len(df)} hallucinated spans loaded.\n")

# ══════════════════════════════════════════════════════════════════════════
# 1. Overall Entity Type Distribution
# ══════════════════════════════════════════════════════════════════════════
entity_counts = df["Entity_Type"].value_counts().reset_index()
entity_counts.columns = ["Entity_Type", "Count"]
entity_counts["Percentage"] = (entity_counts["Count"] / entity_counts["Count"].sum() * 100).round(2)
entity_counts = entity_counts.sort_values("Count", ascending=False)

print("=" * 70)
print("OVERALL ENTITY TYPE DISTRIBUTION")
print("=" * 70)
print(entity_counts.to_string(index=False))
print()

# Save to CSV
out1 = os.path.join(BASE_PATH, "entity_analysis_overall.csv")
entity_counts.to_csv(out1, index=False)
print(f"✅ Saved: {out1}\n")

# ══════════════════════════════════════════════════════════════════════════
# 2. Entity Type × Model (which models hallucinate which entities)
# ══════════════════════════════════════════════════════════════════════════
entity_by_model = df.groupby(["Model_Name", "Entity_Type"]).size().reset_index(name="Count")
entity_by_model_pivot = entity_by_model.pivot(index="Model_Name", columns="Entity_Type", values="Count").fillna(0).astype(int)

# Add total column for sorting
entity_by_model_pivot["Total"] = entity_by_model_pivot.sum(axis=1)
entity_by_model_pivot = entity_by_model_pivot.sort_values("Total", ascending=False)

print("=" * 70)
print("ENTITY TYPE × MODEL (Counts)")
print("=" * 70)
print(entity_by_model_pivot)
print()

# Save to CSV
out2 = os.path.join(BASE_PATH, "entity_analysis_by_model.csv")
entity_by_model_pivot.to_csv(out2)
print(f"✅ Saved: {out2}\n")

# ──────────────────────────────────────────────────────────────────────────
# Percentage view: What % of each model's hallucinations are each entity type?
# ──────────────────────────────────────────────────────────────────────────
entity_by_model_pct = entity_by_model_pivot.drop(columns=["Total"]).div(entity_by_model_pivot["Total"], axis=0) * 100
entity_by_model_pct = entity_by_model_pct.round(2)

print("=" * 70)
print("ENTITY TYPE × MODEL (Percentage)")
print("=" * 70)
print(entity_by_model_pct)
print()

# Save to CSV
out2pct = os.path.join(BASE_PATH, "entity_analysis_by_model_pct.csv")
entity_by_model_pct.to_csv(out2pct)
print(f"✅ Saved: {out2pct}\n")

# ══════════════════════════════════════════════════════════════════════════
# 3. Entity Type × Task Type
# ══════════════════════════════════════════════════════════════════════════
entity_by_task = df.groupby(["Task_Type", "Entity_Type"]).size().reset_index(name="Count")
entity_by_task_pivot = entity_by_task.pivot(index="Task_Type", columns="Entity_Type", values="Count").fillna(0).astype(int)

# Add total column for sorting
entity_by_task_pivot["Total"] = entity_by_task_pivot.sum(axis=1)
entity_by_task_pivot = entity_by_task_pivot.sort_values("Total", ascending=False)

print("=" * 70)
print("ENTITY TYPE × TASK TYPE (Counts)")
print("=" * 70)
print(entity_by_task_pivot)
print()

# Save to CSV
out3 = os.path.join(BASE_PATH, "entity_analysis_by_task.csv")
entity_by_task_pivot.to_csv(out3)
print(f"✅ Saved: {out3}\n")

# ──────────────────────────────────────────────────────────────────────────
# Percentage view
# ──────────────────────────────────────────────────────────────────────────
entity_by_task_pct = entity_by_task_pivot.drop(columns=["Total"]).div(entity_by_task_pivot["Total"], axis=0) * 100
entity_by_task_pct = entity_by_task_pct.round(2)

print("=" * 70)
print("ENTITY TYPE × TASK TYPE (Percentage)")
print("=" * 70)
print(entity_by_task_pct)
print()

# Save to CSV
out3pct = os.path.join(BASE_PATH, "entity_analysis_by_task_pct.csv")
entity_by_task_pct.to_csv(out3pct)
print(f"✅ Saved: {out3pct}\n")

# ══════════════════════════════════════════════════════════════════════════
# 4. Entity Type × Hallucination Type (Baseless vs Conflict)
# ══════════════════════════════════════════════════════════════════════════
entity_by_hall = df.groupby(["Hallucination_Type", "Entity_Type"]).size().reset_index(name="Count")
entity_by_hall_pivot = entity_by_hall.pivot(index="Hallucination_Type", columns="Entity_Type", values="Count").fillna(0).astype(int)

# Add total column
entity_by_hall_pivot["Total"] = entity_by_hall_pivot.sum(axis=1)

print("=" * 70)
print("ENTITY TYPE × HALLUCINATION TYPE (Counts)")
print("=" * 70)
print(entity_by_hall_pivot)
print()

# Save to CSV
out4 = os.path.join(BASE_PATH, "entity_analysis_by_hallucination_type.csv")
entity_by_hall_pivot.to_csv(out4)
print(f"✅ Saved: {out4}\n")

# ──────────────────────────────────────────────────────────────────────────
# Percentage view
# ──────────────────────────────────────────────────────────────────────────
entity_by_hall_pct = entity_by_hall_pivot.drop(columns=["Total"]).div(entity_by_hall_pivot["Total"], axis=0) * 100
entity_by_hall_pct = entity_by_hall_pct.round(2)

print("=" * 70)
print("ENTITY TYPE × HALLUCINATION TYPE (Percentage)")
print("=" * 70)
print(entity_by_hall_pct)
print()

# Save to CSV
out4pct = os.path.join(BASE_PATH, "entity_analysis_by_hallucination_type_pct.csv")
entity_by_hall_pct.to_csv(out4pct)
print(f"✅ Saved: {out4pct}\n")

# ══════════════════════════════════════════════════════════════════════════
# 5. Three-Way Analysis: Model × Task × Entity
# ══════════════════════════════════════════════════════════════════════════
entity_3way = df.groupby(["Model_Name", "Task_Type", "Entity_Type"]).size().reset_index(name="Count")
entity_3way = entity_3way.sort_values(["Model_Name", "Task_Type", "Count"], ascending=[True, True, False])

print("=" * 70)
print("THREE-WAY: MODEL × TASK × ENTITY (Top patterns)")
print("=" * 70)
print(entity_3way.head(30).to_string(index=False))
print()

# Save to CSV
out5 = os.path.join(BASE_PATH, "entity_analysis_three_way.csv")
entity_3way.to_csv(out5, index=False)
print(f"✅ Saved: {out5}\n")

# ══════════════════════════════════════════════════════════════════════════
# 6. Research Insights Summary
# ══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("RESEARCH INSIGHTS")
print("=" * 70)

# Most hallucinated entity type
top_entity = entity_counts.iloc[0]
print(f"📊 Most hallucinated entity: {top_entity['Entity_Type']} ({top_entity['Count']} occurrences, {top_entity['Percentage']}%)")

# Entity comparison
entity_ranks = entity_counts.set_index("Entity_Type")["Count"].to_dict()
insight_pairs = [
    ("Date", "Person"),
    ("Number", "Person"),
    ("Location", "Person"),
    ("Other", "Person"),
]
for e1, e2 in insight_pairs:
    if e1 in entity_ranks and e2 in entity_ranks:
        ratio = entity_ranks[e1] / entity_ranks[e2] if entity_ranks[e2] > 0 else float('inf')
        print(f"📊 {e1}s are hallucinated {ratio:.2f}× more than {e2} names")

print()

# Model-specific patterns
print("🤖 MODEL-SPECIFIC PATTERNS:")
for model in entity_by_model_pct.index[:5]:  # Top 5 models by total
    row = entity_by_model_pct.loc[model]
    top_entity_pct = row.idxmax()
    top_pct = row.max()
    print(f"   • {model}: {top_entity_pct} ({top_pct:.1f}% of hallucinations)")

print()

# Task-specific patterns
print("📝 TASK-SPECIFIC PATTERNS:")
for task in entity_by_task_pct.index:
    row = entity_by_task_pct.loc[task]
    top_entity_pct = row.idxmax()
    top_pct = row.max()
    print(f"   • {task}: {top_entity_pct} ({top_pct:.1f}% of hallucinations)")

print()

# Baseless vs Conflict patterns
print("⚠️  HALLUCINATION TYPE PATTERNS:")
for hall_type in entity_by_hall_pct.index:
    row = entity_by_hall_pct.loc[hall_type]
    top_entity_pct = row.idxmax()
    top_pct = row.max()
    print(f"   • {hall_type}: {top_entity_pct} ({top_pct:.1f}% of hallucinations)")

print()
print("=" * 70)
print("✅ ALL ENTITY ANALYSIS FILES GENERATED")
print("=" * 70)
print("\nGenerated files:")
print(f"  1. {os.path.basename(out1)}")
print(f"  2. {os.path.basename(out2)}")
print(f"  3. {os.path.basename(out2pct)}")
print(f"  4. {os.path.basename(out3)}")
print(f"  5. {os.path.basename(out3pct)}")
print(f"  6. {os.path.basename(out4)}")
print(f"  7. {os.path.basename(out4pct)}")
print(f"  8. {os.path.basename(out5)}")
