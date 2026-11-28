# FPG-GCL wheat stress classification experiments

Experimental code for fuzzy prototype graph contrastive learning with image-text source training and image-only prediction. This package contains data preparation helpers, the full model, three component variants, 11 frozen-backbone comparators, internal/external evaluation, five-shot adaptation and WFD2020 adaptation experiments.

[中文说明](README_zh-CN.md) · [Execution order](docs/EXECUTION_ORDER.md) · [Code inventory](docs/CODE_INVENTORY.md) · [Data sources](docs/DATA.md) · [Experimental protocols](docs/PROTOCOL.md)

## Contents

```text
src/                        10 unchanged model/data/training/evaluation files
run.py                      Stage launcher and run-environment recorder
tools/                      Image restoration, data validation and checkpoint import
commands/                   Numbered Windows CMD launchers, steps 01-09
configs/                    Stage dependencies and recorded experimental settings
metadata/image_index.csv    Retained-image paths, splits, categories and hashes
metadata/source_descriptions/  Original generated descriptions with portable paths
metadata/source_integrity.json  Source and input-data integrity information
docs/                       Experimental setup and execution instructions
label_map.json              Source category IDs
requirements*.txt           Core and optional Qwen dependencies
```

The ten files in `src/` are byte-identical to the original project files. The model, loss function, initialization, optimization and evaluation procedures are preserved. Raw experiment metrics and classification reports remain outputs of the experiment scripts.

## Environment

Use Python 3.10 or 3.11, preferably the environment that produced the existing results. The original dependency lock was not recovered. `requirements.txt` provides candidate compatibility ranges, not a verified historical environment.

Install a compatible CUDA-enabled PyTorch/torchvision pair using the [official instructions](https://pytorch.org/get-started/locally/), then:

```cmd
python -m pip install -r requirements.txt
python -m pip check
```

Only fresh Qwen description generation requires the optional packages:

```cmd
python -m pip install -r requirements-vlm.txt
```

The original description script requires CUDA. Archived generated descriptions can be reused instead. See the model cards for [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32).

Record the actual experiment environment from that environment:

```cmd
python -m pip freeze > environment_training.txt
python -m pip check > pip_check.txt
```

Review any machine-specific installation paths before deliberately adding an environment record to Git. The two files are ignored by default.

## Prepare experimental inputs

Run all commands from the repository root. Download images according to [docs/DATA.md](docs/DATA.md). Restore the exact retained image membership from either raw downloads or an existing prepared dataset:

```cmd
python tools/prepare_data.py --raw-root "PATH_TO_DOWNLOADED_DATASETS" --dry-run
python tools/prepare_data.py --raw-root "PATH_TO_DOWNLOADED_DATASETS"
```

Alternative:

```cmd
python tools/prepare_data.py --prepared-root "PATH_TO_EXISTING_Dataset_v2" --dry-run
python tools/prepare_data.py --prepared-root "PATH_TO_EXISTING_Dataset_v2"
python tools/check_data.py --checksums
```

The helper copies images to a local `Dataset_v2`, verifies SHA-256 and restores generated descriptions. It preserves the recorded partition, class and filename of each image and does not edit inputs. It refuses mismatching existing destination files. It is a new inventory restorer, not the historical image-selection/exclusion script.

If you already have the four trained source checkpoints, import them rather than repeating source training:

```cmd
python tools/import_checkpoints.py --from-dir "PATH_TO_EXISTING_ablation_results_aligned"
```

Raw images, checkpoints and large feature caches are not bundled and are ignored by Git.

## Execute the experiments

```cmd
python run.py --list
python run.py train_full --dry-run
```

`--list`, `--dry-run` and helper `--help` commands do not import model modules or run inference. For a complete new run, execute the following stages as needed:

```cmd
python run.py describe
python run.py train_full
python run.py train_ablation
python run.py evaluate
python run.py frozen_baselines
python run.py fewshot
python run.py wfd45
python run.py wfd_scaling
```

Skip `describe` when using the archived descriptions. The generator resumes existing records; use a fresh dataset workspace for a different generation configuration. Skip source training when you have imported corresponding checkpoints.

Each stage has its own numbered `.cmd` file. Steps 05-09 reload the source checkpoints and are separate protocols, rather than cumulative adaptation steps. `run.py` checks input paths and records package versions and code hashes for new runs in `run_metadata/`.

The original scripts use relative paths. Do not change into `src/` before running them. `--work-dir "PATH_TO_WORKSPACE"` can select a separate runtime directory with the same data/checkpoint structure. New experiments write the original output filenames and may replace previous outputs in the selected workspace. Scientific parameters remain in the `src/` files; `configs/experiment_protocol.json` documents them without overriding them.

## Experimental interpretation

The original reverse contrastive target remains the transpose of the forward normalized weights, without extra reverse row normalization. Source training uses one recorded seed. External transfer uses a known target vocabulary. Five-shot queries exclude support images, whereas the no-adaptation setting includes all retained images.

WFD2020's 45-epoch and 40-epoch adaptation programs select scores on a repeatedly monitored 144-image partition. These are exploratory records. The projected control updates one ViT block and other variants update two; fusion and loss settings also differ. At the smallest scaling fraction, two target classes are absent. Scaling balanced accuracy is from the final epoch, unlike selected accuracy/F1. See [docs/PROTOCOL.md](docs/PROTOCOL.md) before interpreting those outputs.

## License and attribution

Author identities, a project code license and an exact historical environment record have not been supplied. Add actual attribution and the chosen code license before public release. Dataset/model terms remain separate; see [LICENSE_NOTICE.md](LICENSE_NOTICE.md).
