
PYTHON ?= python

.PHONY: audit predict

audit:
	$(PYTHON) -m src.transferguard.data_audit --input data/train.csv --output reports

predict:
	$(PYTHON) -m src.transferguard.predict_csv --input "$(INPUT)" --output "$(OUTPUT)"
