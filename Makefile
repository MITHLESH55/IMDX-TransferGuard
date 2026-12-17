
PYTHON ?= python

.PHONY: audit tune train calibrate evaluate explain drift validate run predict docker-build docker-up docker-down

audit:
	$(PYTHON) -m src.transferguard.data_audit --input data/train.csv --output reports

tune:
	$(PYTHON) -m src.transferguard.tune_lightgbm

train:
	$(PYTHON) -m src.transferguard.train_models

calibrate:
	$(PYTHON) -m src.transferguard.calibration
	$(PYTHON) -m src.transferguard.reliability

evaluate:
	$(PYTHON) -m src.transferguard.operational_evaluation

explain:
	$(PYTHON) -m src.transferguard.explainability

drift:
	$(PYTHON) -m src.transferguard.drift

validate:
	$(PYTHON) -m src.transferguard.validation_experiments

run: audit tune train calibrate evaluate explain drift validate

predict:
	$(PYTHON) -m src.transferguard.predict_csv --input "$(INPUT)" --output "$(OUTPUT)"

docker-build:
	docker compose build

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
