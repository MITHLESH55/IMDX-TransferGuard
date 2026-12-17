# Decisions and assumptions

## Confirmed from the supplied data dictionary

1. Prediction happens at job start.
2. Target is `failed` (1 = failed, 0 = succeeded).
3. `job_id` is an identifier and will not be used as a predictive feature.
4. Exclude `actual_duration_s`, `retry_count`, `partial_bytes_transferred`, and `error_code` because they are available only after job completion.
5. The initial feature candidates are the 14 fields explicitly marked known at job start in the data dictionary, excluding `job_id`.
6. Use time-based and tenant-grouped validation; report random-split results only as a comparison.
7. Optimise the supplied operational cost matrix, not accuracy alone.

## Decisions still to be made from validation evidence

- Exact time split date(s) and tenant holdout strategy.
- Model hyperparameters and final model choice.
- Calibration method and calibration data partition.
- Out-of-distribution / abstention rules and their review rate.
- Drift thresholds and which features to monitor.
- Whether external API hosting is feasible; if not, document and test the local stand-in.

## Do not invent results

Add measured scores, thresholds, drift findings and limitations only after running the relevant experiments.
