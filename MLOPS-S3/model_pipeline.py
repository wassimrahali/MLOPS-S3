"""
model_pipeline.py
-----------------
Fonctions modulaires du pipeline ML (prédiction du churn bancaire).
Issu de la modularisation du notebook `customer_churn.ipynb`.

Étapes : prepare_data -> train_model -> evaluate_model -> save_model / load_model
Suivi des expériences avec MLflow (params, métriques, modèle, artefacts).
"""

import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Configuration MLflow (même backend que la commande `mlflow ui`)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn_prediction")

# Colonnes supprimées (identifiants / texte libre / colonne jugée non retenue dans le notebook)
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"
# Équivalent de LabelEncoder (ordre alphabétique) : Female -> 0, Male -> 1
GENDER_MAPPING = {"Female": 0, "Male": 1}

# Ordre des features attendu par le modèle
FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """
    Charge et prétraite les données, puis les sépare en train/test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test (0 < test_size < 1).
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1.")

    df = pd.read_csv(csv_path)

    missing = {TARGET, "Gender", *COLUMNS_TO_DROP} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {sorted(missing)}")

    # Nettoyage : doublons et valeurs manquantes
    df = df.drop_duplicates().dropna()

    # Encodage de Gender
    df["Gender"] = df["Gender"].map(GENDER_MAPPING)
    if df["Gender"].isna().any():
        raise ValueError("Valeurs inattendues dans la colonne Gender.")

    # Suppression des colonnes inutiles
    df = df.drop(columns=COLUMNS_TO_DROP)

    X = df.drop(columns=[TARGET])[FEATURE_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"[prepare_data] Train : {X_train.shape} | Test : {X_test.shape}")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un RandomForestClassifier et le suit avec MLflow.

    Args:
        X_train (pd.DataFrame): features d'entraînement.
        y_train (pd.Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine pour la reproductibilité.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    if len(X_train) != len(y_train):
        raise ValueError("X_train et y_train n'ont pas la même longueur.")

    with mlflow.start_run(run_name="training"):
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        model.fit(X_train, y_train)

        # Hyperparamètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)

        # Métrique d'entraînement
        mlflow.log_metric("train_accuracy", model.score(X_train, y_train))

        # Le modèle lui-même
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="ChurnPredictionModel",
        )
    print(f"[train_model] RandomForest entraîné ({n_estimators} arbres).")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue le modèle : accuracy, matrice de confusion, rapport de classification.
    Les résultats sont aussi enregistrés dans MLflow.

    Args:
        model: modèle entraîné.
        X_test (pd.DataFrame): features de test.
        y_test (pd.Series): cible de test.

    Returns:
        dict: {"accuracy": float, "confusion_matrix": ndarray, "report": str}
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
        mlflow.log_metric("test_recall", recall_score(y_test, y_pred))
        mlflow.log_metric("test_f1", f1_score(y_test, y_pred))
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_dict({"confusion_matrix": matrix.tolist()}, "confusion_matrix.json")

    print(f"[evaluate_model] Accuracy : {accuracy * 100:.2f}%")
    print("Matrice de confusion :\n", matrix)
    print("Rapport de classification :\n", report)
    return {"accuracy": accuracy, "confusion_matrix": matrix, "report": report}


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarde le modèle avec joblib.

    Args:
        model: modèle entraîné.
        path (str): chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"[save_model] Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """
    Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): chemin du fichier modèle.

    Returns:
        Modèle chargé.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    model = joblib.load(path)
    print(f"[load_model] Modèle chargé : {path}")
    return model


def predict_customer(model, customer):
    """
    Prédit le churn pour un client (exemple du notebook).

    Args:
        model: modèle entraîné.
        customer (list): valeurs dans l'ordre de FEATURE_COLUMNS.

    Returns:
        int: 1 si le client risque de partir, 0 sinon.
    """
    if len(customer) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"{len(FEATURE_COLUMNS)} valeurs attendues : {FEATURE_COLUMNS}"
        )
    row = pd.DataFrame([customer], columns=FEATURE_COLUMNS)
    return int(model.predict(row)[0])
