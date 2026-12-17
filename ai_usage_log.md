# AI Usage Log

This log records the actual AI assistance used during the assignment. I used ChatGPT as a development and learning assistant to understand requirements, plan implementation, review code, troubleshoot errors and interpret experimental results.

I ran the code locally, inspected outputs, executed tests, checked Docker behaviour and made implementation decisions. I am responsible for understanding and explaining the submitted project. AI assistance is disclosed below.

## 1. Assistance Log

| Date (IST) | Tool | Assistance Requested | My Verification and Contribution |
|---|---|---|---|
| 17 Dec 2026 | ChatGPT | Help interpret the assignment, inspect the data contract, identify leakage risks and plan the data audit. | I ran the audit locally and checked the results against the supplied data dictionary. |
| 17 Dec 2026 | ChatGPT | Explain and help implement temporal, random and tenant-held-out validation experiments. | I ran the experiments, inspected split sizes and metrics, and reviewed the evaluation workflow after identifying a probability-calibration issue. |
| 17 Dec 2026 | ChatGPT | Help implement calibration, cost-aware decisions, OOD detection and drift evaluation. | I ran the training and evaluation scripts and inspected the generated CSV reports and plots. |
| 17 Dec 2026 | ChatGPT | Help compare LightGBM hyperparameter configurations and interpret tuning results. | I ran four configurations, compared ROC-AUC, PR-AUC, Brier score and runtime, and updated the selected parameters in `modeling.py`. |
| 17 Dec 2026 | ChatGPT | Help implement SHAP explanations and API prediction explanations, including model-version reporting. | I ran the explanation and API workflows, inspected prediction responses and tested the returned feature contributions. |
| 17 Dec 2026 | ChatGPT | Help update future CSV validation to require `job_start_ts` and reject invalid or non-future timestamps. | I updated the CSV test fixtures, ran the prediction command on a sample future batch and verified the output and OOD review decision. |
| 17 Dec 2026 | ChatGPT | Help debug Docker dependencies, Windows commands and repository reproducibility. | I reproduced the errors, applied dependency and command corrections, rebuilt the container, tested the endpoints and pushed working milestones to GitHub. |
| 17 Dec 2026 | ChatGPT | Help review documentation, experimental evidence, assignment traceability and submission readiness. | I reviewed and updated the README, decisions, assumptions, requirements traceability and this AI usage log against the actual implementation and experiment results. |

## 2. AI Outputs That Were Wrong, Incomplete or Unsafe

The following are actual issues encountered during development. I have included how I identified and corrected each issue.

| # | AI Suggestion / Output | Why It Was Wrong or Incomplete | How I Detected It | Correction | Evidence |
|---|---|---|---|---|---|
| 1 | ChatGPT suggested using `make` directly in Windows PowerShell. | GNU Make was not available under the command name `make` in my PowerShell environment. | PowerShell returned that `make` was not recognized. | I used the installed `mingw32-make` command instead. | The original command failed; the equivalent Makefile commands were successfully executed using `mingw32-make`. |
| 2 | ChatGPT initially provided Docker dependency instructions that omitted LightGBM. | The application imports LightGBM through its model pipeline, so the container could not start without that dependency. | The Docker container reported `ModuleNotFoundError: No module named 'lightgbm'`. | I added LightGBM to the Docker requirements and installed the required `libgomp1` system library, then rebuilt the image. | The rebuilt Docker container became healthy and its prediction endpoints were tested successfully. |
| 3 | AI-assisted evaluation code initially applied the 9.09% cost-derived threshold directly to raw, uncalibrated model probabilities. | The threshold was derived for calibrated probabilities. Applying it to raw probabilities made the operational alert and cost results misleading. | I inspected the unexpectedly high alert rates and reviewed the order of probability processing and decision-making. | I used a separate calibration partition, fitted a sigmoid calibrator on that partition and applied the cost threshold to calibrated validation probabilities. Raw-probability policy results were retained only as diagnostics. | The corrected `validation_experiments.py` and `operational_evaluation.py` scripts produce calibrated policy comparisons. The full test suite passed. |

## 3. Responsible AI Usage and Verification

- I did not use real customer, company or personal data.
- I did not treat AI-generated metrics as evidence without running the experiments.
- I inspected the generated reports and compared model results before selecting the LightGBM configuration.
- I reviewed the implementation and tested the API, CSV prediction workflow and Docker container.
- The intentionally leaky model is labelled diagnostic-only and is not used by the API.
- I maintained a separate final chronological holdout and did not use it for model selection.
- I reviewed AI-generated suggestions and corrected issues when local execution or inspection showed they were incomplete or incorrect.
- I used ChatGPT for explanations and troubleshooting, but I am responsible for understanding and explaining the submitted implementation.
- I will not claim a public cloud deployment; the tested deployment is local Docker.

## 4. Verification Summary

| Verification | Result |
|---|---|
| Automated test suite | 42 tests passed |
| CSV future timestamp validation | Tested successfully |
| CSV prediction workflow | Executed successfully on a sample batch |
| API single and batch prediction | Tested locally |
| Docker container | Built and reached healthy status |
| Docker prediction endpoint | Tested successfully |
| Makefile workflow | Dry-run commands verified |
| Git milestones | Committed and pushed to the project repository |

The verification results above describe the local development environment and tests performed during the assignment. They do not represent a public production deployment or a public cloud performance guarantee.