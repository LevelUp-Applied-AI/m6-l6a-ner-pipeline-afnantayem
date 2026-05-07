import spacy
import pandas as pd
from spacy.pipeline import EntityRuler
from collections import Counter
from sklearn.metrics import precision_score, recall_score, f1_score


# -----------------------------
# Load base model
# -----------------------------
nlp_base = spacy.load("en_core_web_sm")


# -----------------------------
# Custom climate patterns
# At least 10 patterns
# -----------------------------
patterns = [
    {"label": "AGREEMENT", "pattern": "Paris Agreement"},
    {"label": "AGREEMENT", "pattern": "Kyoto Protocol"},

    {"label": "CLIMATE_EVENT", "pattern": "COP28"},
    {"label": "CLIMATE_EVENT", "pattern": "COP27"},
    {"label": "CLIMATE_EVENT", "pattern": "COP26"},

    {"label": "REPORT", "pattern": "IPCC AR6"},
    {"label": "REPORT", "pattern": "IPCC report"},
    {"label": "REPORT", "pattern": "UN climate report"},

    {"label": "THRESHOLD", "pattern": "1.5°C"},
    {"label": "THRESHOLD", "pattern": "2°C target"},

    {"label": "POLICY", "pattern": "carbon tax"},
    {"label": "POLICY", "pattern": "net zero emissions"}
]


# -----------------------------
# Create pipeline with ruler BEFORE ner
# -----------------------------
nlp_before = spacy.load("en_core_web_sm")
ruler_before = nlp_before.add_pipe("entity_ruler", before="ner")
ruler_before.add_patterns(patterns)


# -----------------------------
# Create pipeline with ruler AFTER ner
# -----------------------------
nlp_after = spacy.load("en_core_web_sm")
ruler_after = nlp_after.add_pipe("entity_ruler", after="ner")
ruler_after.add_patterns(patterns)


# -----------------------------
# Test sample text
# -----------------------------
sample_text = """
At COP28, world leaders discussed the Paris Agreement,
IPCC AR6 findings, and the 2°C target.
"""

print("\nBASE MODEL RESULTS:")
doc_base = nlp_base(sample_text)
for ent in doc_base.ents:
    print(ent.text, ent.label_)


print("\nENTITY RULER BEFORE NER:")
doc_before = nlp_before(sample_text)
for ent in doc_before.ents:
    print(ent.text, ent.label_)


print("\nENTITY RULER AFTER NER:")
doc_after = nlp_after(sample_text)
for ent in doc_after.ents:
    print(ent.text, ent.label_)


# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("data/climate_articles.csv")


def extract_entities(nlp_model, texts):
    entities = []

    for text in texts:
        doc = nlp_model(text)

        for ent in doc.ents:
            entities.append((ent.text, ent.label_))

    return entities


# Use first 20 rows for comparison
texts = df["text"].head(20)

base_entities = extract_entities(nlp_base, texts)
custom_entities = extract_entities(nlp_before, texts)


print("\nBase entity count:", len(base_entities))
print("Custom entity count:", len(custom_entities))

print("\nTop base labels:")
print(Counter([label for _, label in base_entities]))

print("\nTop custom labels:")
print(Counter([label for _, label in custom_entities]))


# -----------------------------
# Evaluate using gold entities
# -----------------------------
gold_df = pd.read_csv("data/gold_entities.csv")

valid_labels = {
    "ORG",
    "GPE",
    "DATE",
    "LAW",
    "MONEY",
    "PERSON",
    "QUANTITY",
    "LOC",
    "EVENT",
    "WORK_OF_ART"
}

y_true = []
y_pred = []

for _, row in gold_df.iterrows():
    entity_text = row["entity_text"]
    gold_label = row["entity_label"]

    doc = nlp_before(entity_text)

    predicted_label = "NONE"

    for ent in doc.ents:
        predicted_label = ent.label_
        break

    y_true.append(gold_label)
    y_pred.append(predicted_label)


precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nEvaluation Results:")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)