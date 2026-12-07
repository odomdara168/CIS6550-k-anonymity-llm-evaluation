# CIS*6550 — Supporting materials

Comparing LLM-assisted and classical re-identification attacks on k-anonymized data

This package contains the source code, aggregate results, validation records and figures for the local-model experiments. It is intended for review alongside the technical report. All five anonymization configurations and six experimental methods are represented.

## Package contents

- `code`: Stage 1 and Stage 2–4 source files and the six generalization hierarchies.
- `aggregates`: final experimental tables, statistical comparisons and generation/validation summaries.
- `supplementary`: the later B1 and B3 timing measurements and rerun evidence. These supplement rather than replace the original cost table.
- `validation`: integrity records and a summary of the sampled biography review.
- `figures`: six figures in PNG and SVG format. `make_figures.py` reproduces them using the aggregate tables.
- `documentation`: earlier Stage 1/2 working notes (historical) and updated experiment notes.
- `file_manifest.csv`: SHA-256 checksums of the packaged evidence, excluding the manifest and package summary themselves.

## Review the findings

Start with `documentation/experiment_notes.md`, then inspect the aggregate tables and figures. Most accuracy values in the CSV files are fractions between zero and one. The statistical comparison tables use percentages and percentage-point differences. Keep expected tie-averaged results separate from observed LLM ranking results.

## Reproduction

The original Stage 1 run used ARX 3.9.2 and OpenJDK 21 in a Linux environment. Later stages used Windows 11, Python 3.12.10, NumPy 2.5.1, spaCy 3.8.18 and Ollama 0.40.21 with `qwen2.5:3b` (digest prefix `357c53fb659c`). The experiment dependencies are listed in `requirements.txt`. Java is needed only for rerunning Stage 1. The figure dependencies are listed separately; install them in a suitable Python environment if needed, then run `python make_figures.py` from this package. The supplied figures can be inspected without installing anything.

For full reproduction, use a separate copy of the original working directories. The code in this review package is not a standalone one-command reproduction environment: scripts expect the original directory layout, data, metadata and in some cases existing run directories and hashes. The original dataset archive and ARX JAR can be obtained from their official sources below and checked against `aggregates/input_sha256.txt`. The original input hashes were verified on the researcher's laptop. Different archive packaging may yield a different hash even if the contents appear similar. Do not overwrite the original working directories when testing reproduction.

- UCI Adult: https://archive.ics.uci.edu/dataset/2/adult
- ARX: https://arx.deidentifier.org/ (version 3.9.2)
- Ollama model: https://ollama.com/library/qwen2.5:3b

The local working directories retain the anonymized releases, benchmark-derived profiles and biographies, evaluation mappings and checkpoints. These are intentionally excluded here to avoid distributing row-level linkage material. Full checkpoint-level verification requires controlled access to those directories; aggregate figures and summaries can be reviewed directly. No attempt was made to identify real individuals. No hosted LLM was used. Do not upload the private materials to a public repository or an external model service.

### Commands in a controlled working copy

From the Stage 1 directory, with the verified inputs and Java 21 available:

```powershell
python scripts/prepare_data.py adult.zip
javac -cp libarx-3.9.2.jar -d . scripts/Anonymize.java
java -Xmx3g -cp 'libarx-3.9.2.jar;.' Anonymize .
python scripts/validate_anonymization.py
```

The equivalent Linux Java classpath separator is `:` instead of `;`. These commands regenerate outputs. From the Stage 2 directory, the final local experiment commands were:

```powershell
python scripts/stage3_preflight_b1.py --b1-only
python scripts/stage3_b2.py
python scripts/stage3_b3.py --b2-dir "..\stage3_b2_20261207_024556_948593Z"
python scripts/stage3_l1.py --model qwen2.5:3b --confirm-local
python scripts/stage3_l2_sensitivity.py --candidate-cap 96 --limit 500 --confirm-local
python scripts/stage3_l3.py --model qwen2.5:3b --limit 500 --confirm-local
python scripts/stage4_paired_evaluation.py
python scripts/stage4_linkage_statistics.py
python scripts/stage4_confidence_cost.py
python scripts/stage4_repeatability.py --confirm-local
python scripts/verify_stage4_repeatability.py
```

The B2 directory argument refers to the original run; adapt it for a fresh run. Stage 2 preparation and generation used `prepare_profiles.py`, `generate_bios_v2.py` and `recover_bios_v2.py`. The original data, exact biography and metadata hashes, local-only model settings and run-specific directory names must be retained or accounted for. Some scripts automatically select prior runs, and some check fixed hashes; do not assume a fresh regeneration can resume old checkpoints. See source and historical working notes for details. Do not run these commands in the original evidence directory just to review results.

## Scope

The original proposal included a hosted frontier LLM. Due to time and cost constraints, we limited the experiments to the local Qwen2.5 3B model. The findings therefore do not establish how larger models would perform. See the experiment notes for other limitations.
