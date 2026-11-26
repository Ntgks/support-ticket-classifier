import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

def test_predict_invoice_ticket():
    response = client.post("/predict", json={"text": "I need help with my invoice"})

    assert response.status_code == 200
    assert response.json() == {"category": "billing"}

@pytest.mark.parametrize("text", ["", "   ", "a" * 2001])
def test_predict_rejects_invalid_text(text):
    response = client.post("/predict", json={"text": text})

    assert response.status_code == 422