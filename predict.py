from pathlib import Path

from joblib import load

model_path = Path(__file__).with_name("tickets_classifier.joblib")
model = load(model_path)

ticket = input("Enter a support ticket: ").strip()

if ticket:
    prediction = model.predict([ticket])[0]
    print(f"Predicted category: {prediction}")
else:
    print(f"Please enter a support ticket.")