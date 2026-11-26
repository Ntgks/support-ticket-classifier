import csv 
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from joblib import dump

csv_path = Path(__file__).with_name("tickets.csv")

texts = []
categories = []

with csv_path.open(encoding="utf-8-sig", newline="") as file :
    reader = csv.DictReader(file)

    for row in reader:
        texts.append(row["text"])
        categories.append(row["category"])

print(f"Loaded {len(texts)} tickets.")
print(f"First example: {texts[0]} -> {categories[0]}")

train_texts, test_texts, train_categories, test_categories = train_test_split(
    texts, categories, test_size=0.25, random_state=42, stratify=categories
)

model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model.fit(train_texts, train_categories)

predictions = model.predict(test_texts)

for text, expected, predicted in zip(test_texts, test_categories, predictions):
    print(f"{text} | Expected: {expected} | Predicted: {predicted}")

accuracy = accuracy_score(test_categories, predictions)
macro_f1 = f1_score(test_categories, predictions, average="macro")

print(f"Accuracy: {accuracy:.1%}")
print(f"Macro F1: {macro_f1:.3%}")

model_path = Path(__file__).with_name("tickets_classifier.joblib")
dump(model, model_path)

print(f"Saved model: {model_path.name}")