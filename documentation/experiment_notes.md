# Experiment notes

## Dataset and profiles

We used the UCI Adult benchmark and created releases at k = 2, 5, 10 and 25, with an additional k = 10, distinct l = 2 configuration. Six attributes were generalized as quasi-identifiers. Occupation and hours per week remained available, and income was treated as the sensitive attribute. The 500 targets were sampled from records retained in all five releases, so the cohort excludes suppressed records.

The structured profiles contained simulated missing values and numeric perturbations. Biographies were produced through constrained LLM phrase selection and deterministic rendering, not unrestricted free-form generation. The final recovery run completed all 500 biographies (493 original and seven recovered). The researcher reviewed a random sample of 30 biographies; 25 were classified as clear matches and five as ambiguous because of marital-status wording. AI assisted the secondary check and recording of the agreed classifications. This sample does not establish that every biography is semantically correct. The original generation summary is retained unchanged.

## Methods and interpretation

B1 uses random selection among QI-compatible records. B2 uses a supervised Fellegi–Sunter-style score; its calibration excludes the evaluation cohort but assumes access to labelled benchmark pairs and the synthetic noise design. B3 uses regex and spaCy PhraseMatcher with the generator's approved vocabulary. Its extracted fields matched the structured inputs, so B3 reuses B2 scores rather than running linkage independently. L1 uses Qwen to extract fields from biographies and applies the same classical evaluator. The constrained language favours the rule-based extractor.

L2 ranks samples of up to 96 candidates from a compatible pool. The true benchmark row can be outside that sample. Both profile conditions use shared noisy structured-QI blocking. Compare L2 only with its matched candidate-set baselines. L3 predicts the binary income category using either a profile alone or the profile plus aggregate counts from a compatible group. Group counts may include evaluation-cohort records; individual income labels are not supplied to the model. These are benchmark experiments, not real identity lookups.

## Evaluation and limitations

The classical scores are expected success under uniform tie-breaking, whereas L2/L3 report observed outcomes. The nominal 1/k reference is not the same as the random baseline computed from actual compatible pool sizes. Confidence scores are uncalibrated likelihood-ratio proxies and are available only for the classical scoring pipeline. The 0.90 threshold does not guarantee 90% precision.

Paired bootstrap intervals are exploratory and unadjusted; they assume independent targets. Holm correction applies to the binary McNemar tests only. Repeatability uses the original matched 30-target subset and two fresh runs for each LLM method, not full-cohort or varied-seed variance. The checkpoint verifier passed 709 checks in the researcher's local environment; this is not an independent validation of model predictions.

The original cost table preserves the measurements available when it was created. B1 and B3 were subsequently timed using PowerShell; the supplementary table records those times. B3 excludes independent linkage computation. Classical workflow wall time and summed LLM request time are not directly comparable. Normalized time per 1,000 targets is a descriptive scaling of the measured workload, not a prediction. Local inference incurred no external API fees; electricity and hardware costs were not measured.

The hosted frontier model was omitted due to time and cost constraints. Results are specific to the local model, benchmark, profile design and candidate-selection procedure.
