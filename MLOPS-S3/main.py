"""
main.py
-------
API REST FastAPI pour le pipeline ML - Churn Modelling.

Endpoints:
    GET  /
    GET  /health
    POST /predict
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path

from model_pipeline import (
    load_model,
    predict_customer,
    prepare_data,
    train_model,
    save_model,
    evaluate_model,
)

app = FastAPI(
    title="Churn Prediction API",
    description="API de prédiction du départ des clients.",
    version="1.0.0",
)

MODEL_PATH = "classifier.joblib"
DATA_PATH = "Churn_Modelling.csv"


# Input data: 9 features required by the model
class Customer(BaseModel):
    CreditScore: float
    Gender: float
    Age: float
    Tenure: float
    Balance: float
    NumOfProducts: float
    HasCrCard: float
    IsActiveMember: float
    EstimatedSalary: float


@app.get("/")
def home():
    return {
        "message": "Churn Prediction API is running",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_exists": Path(MODEL_PATH).exists(),
    }


@app.post("/predict")
def predict(customer: Customer):
    try:
        model = load_model(MODEL_PATH)

        customer_data = [
            customer.CreditScore,
            customer.Gender,
            customer.Age,
            customer.Tenure,
            customer.Balance,
            customer.NumOfProducts,
            customer.HasCrCard,
            customer.IsActiveMember,
            customer.EstimatedSalary,
        ]

        result = predict_customer(model, customer_data)

        return {
            "prediction": int(result),
            "churn": bool(result),
            "message": ("Le client va partir" if result else "Le client reste"),
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Modèle introuvable. Entraînez le modèle d'abord.",
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/train")
def train():
    try:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)

        model = train_model(X_train, y_train)
        save_model(model, MODEL_PATH)

        evaluation = evaluate_model(model, X_test, y_test)

        return {
            "message": "Modèle entraîné et sauvegardé",
            "model": MODEL_PATH,
            "evaluation": str(evaluation),
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
