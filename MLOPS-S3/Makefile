.PHONY: mlflow-ui train evaluate

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000

train:
	python pipeline_prefect.py --flow train

evaluate:
	python pipeline_prefect.py --flow evaluate