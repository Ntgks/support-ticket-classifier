from pathlib import Path

from fastapi import FastAPI
from joblib import load
from pydantic import BaseModel, StringConstraints
from typing import Annotated

app = FastAPI()

model_path = Path(__file__).with_name("tickets_classifier.joblib")
model = load(model_path)

class TicketRequests(BaseModel):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(ticket: TicketRequests):
    category = model.predict([ticket.text])[0]
    return {"category": str(category)}