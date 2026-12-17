PYTHON ?= python

.PHONY: audit
audit:
	$(PYTHON) -m src.transferguard.data_audit --input data/train.csv --output reports
