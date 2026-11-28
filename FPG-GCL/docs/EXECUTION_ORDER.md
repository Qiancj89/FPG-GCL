# Experimental execution order

Run commands from the repository root in the intended Python environment. The numbered CMD launchers execute only their own stage and stop on failure.

| Step | Entry point | Required inputs | Experimental output |
|---|---|---|---|
| 01 | `tools/prepare_data.py` | Raw or prepared images; retained-image manifest | Local `Dataset_v2` and restored descriptions |
| 01b | `tools/check_data.py` | Prepared images and descriptions | Input membership, path, size and optional SHA-256 checks |
| 02 optional | `src/text_generation.py` | Source image splits, Qwen2.5-VL | Three source image-text JSONL files |
| 03 | `src/train_full_fpg_gcl_fixed.py` | Source train/valid pairs, CLIP | Full source checkpoint |
| 04 | `src/run_ablation_study.py` | Source train/valid pairs, CLIP | Three component checkpoints and validation scores |
| 05 | `src/evaluate_internal_test.py` | Four checkpoints; internal and external images | Internal/external metrics and full-model class report |
| 06 | `src/run_frozen_baselines.py` | Source splits, two external sets, full checkpoint | Metrics for 11 frozen-backbone comparators plus full model |
| 07 | `src/adapt_external_fewshot.py` | Four source checkpoints, three external sets | Five-shot adaptation/query metrics |
| 08 | `src/train_eval_wfd2020_top2_unfreeze.py` | Four source checkpoints, WFD2020 | 45-epoch adaptation metrics and class report |
| 09 | `src/train_wfd2020_data_scaling.py` | Four source checkpoints, WFD2020 | Metrics at eight training-pool fractions |

`dataset.py` and `model_fpg_gcl.py` are imported modules. They are not separate execution stages. Checkpoint import is an alternative to repeated source training. Stages 05-09 reload the source checkpoints; target adaptation does not carry over from one stage to the next.

## Windows CMD commands

```cmd
cd /d "F:\other\FPG-GCL-GitHub"
python run.py --list
python tools/prepare_data.py --prepared-root "F:\other\Dataset_v2" --dry-run
python tools/prepare_data.py --prepared-root "F:\other\Dataset_v2"
python tools/check_data.py --checksums
```

If source checkpoints already exist:

```cmd
python tools/import_checkpoints.py --from-dir "F:\other\ablation_results_aligned"
```

For new source training instead:

```cmd
python run.py train_full
python run.py train_ablation
```

Then select the required experiment stages:

```cmd
python run.py evaluate
python run.py frozen_baselines
python run.py fewshot
python run.py wfd45
python run.py wfd_scaling
```

The archived descriptions are restored by default, so fresh Qwen generation is optional. For a new description experiment, prepare a fresh output with `--images-only`, install `requirements-vlm.txt`, then execute `python run.py describe` before source training. Do not mix different description-generation settings through the original resume mechanism.

## Working-directory contract

The launcher defaults to the repository root. Do not change into `src/` before running an original script. A separate `--work-dir` needs this structure:

```text
label_map.json
Dataset_v2/
  Kaggle/train/<class>/<image>
  Kaggle/valid/<class>/<image>
  Kaggle/test/<class>/<image>
  Kaggle_multimodal_pairs_en/{train,valid,test}_pairs.jsonl
  WFD2020/<class>/<image>
  MSWDD2022/<class>/<image>
  Bangladesh/<class>/<image>
ablation_results_aligned/
  best_full.pth
  best_baseline.pth
  best_no_fuzzy.pth
  best_no_graph.pth
```

Source training creates its output checkpoint directory. The label order must match the released `label_map.json`. `run.py --dry-run` only prints a stage plan, even when prerequisites do not yet exist.

## Outputs and cache

Original experiment output filenames are retained. New runs can overwrite metrics or best source checkpoints within their work directory. Use a separate prepared workspace for runs that must remain independent.

Both WFD programs reuse `evaluation_v2_results/wfd2020_layer10_hidden_cache.pt`. The original format stores tensors and labels without a complete sample-path/configuration fingerprint. Reuse only for identical ordered images, preprocessing and CLIP weights. Start a changed protocol with a new workspace/cache.

New run metadata records relevant installed package versions and source hashes. It does not change random-seed placement or reconstruct metadata from earlier experiments. The JSON protocol file documents existing settings; edit experimental source parameters deliberately if conducting a separately documented new experiment.
