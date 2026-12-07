"""Tests unitaires simples : python -m pytest test_pipeline.py  (ou python test_pipeline.py)"""
import os
import tempfile

from model_pipeline import (evaluate_model, load_model, prepare_data,
                            save_model, train_model)


def test_pipeline():
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert len(X_train) > len(X_test) > 0
    assert "Surname" not in X_train.columns

    model = train_model(X_train, y_train, n_estimators=10)
    res = evaluate_model(model, X_test, y_test)
    assert 0.7 < res["accuracy"] <= 1

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.joblib")
        save_model(model, path)
        assert load_model(path).predict(X_test).shape[0] == len(X_test)


if __name__ == "__main__":
    test_pipeline()
    print("OK")
