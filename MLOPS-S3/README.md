# Atelier 2 - Modularisation du code (Churn Modelling)

## Structure
- `model_pipeline.py` : fonctions `prepare_data`, `train_model`, `evaluate_model`, `save_model`, `load_model` (+ `predict_customer`)
- `main.py` : exécution via arguments CLI
- `test_pipeline.py` : test des fonctions
- `Churn_Modelling.csv` : données
- `requirements.txt`

## Installation (WSL)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Utilisation
```bash
python main.py --all                # prepare + train + save + evaluate
python main.py --train              # entraîne et sauvegarde classifier.joblib
python main.py --evaluate           # évalue le modèle sauvegardé
python main.py --predict 850 0 43 2 125510.82 1 1 1 79084.10
python test_pipeline.py             # tests
```
