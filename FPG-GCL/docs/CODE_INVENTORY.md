# Experimental code inventory

The ten core Python files in `src/` are unchanged copies of the current project sources. Their SHA-256 records are in `metadata/source_integrity.json`.

| File | Experimental role | Command |
|---|---|---|
| `src/dataset.py` | Source image/text Dataset; path and category alignment | Imported module |
| `src/model_fpg_gcl.py` | Fuzzy prototypes, graph reasoning, original contrastive objective and full network | Imported module |
| `src/text_generation.py` | Qwen symptom-description generation | `python run.py describe` |
| `src/train_full_fpg_gcl_fixed.py` | Full source-model training | `python run.py train_full` |
| `src/run_ablation_study.py` | Three source component variants | `python run.py train_ablation` |
| `src/evaluate_internal_test.py` | Internal/external image-only evaluation and model-loading interface | `python run.py evaluate` |
| `src/run_frozen_baselines.py` | 11 frozen-backbone comparators and full-model evaluation | `python run.py frozen_baselines` |
| `src/adapt_external_fewshot.py` | External five-shot target adaptation and query evaluation | `python run.py fewshot` |
| `src/train_eval_wfd2020_top2_unfreeze.py` | WFD2020 45-epoch adaptation | `python run.py wfd45` |
| `src/train_wfd2020_data_scaling.py` | WFD2020 training-pool fraction experiments | `python run.py wfd_scaling` |

Experimental helpers:

- `tools/common.py`: safe paths, hashes, manifest/JSON readers.
- `tools/prepare_data.py`: restore retained images and original descriptions without reselection.
- `tools/check_data.py`: check the prepared input inventory and description coverage.
- `tools/import_checkpoints.py`: copy/verify the four already trained source checkpoints without loading them.
- `run.py`: ordered execution, prerequisite checks and environment metadata for new runs.

The launcher, helpers and numbered CMD files are release conveniences. They do not introduce a different model or alter the original training objective.
