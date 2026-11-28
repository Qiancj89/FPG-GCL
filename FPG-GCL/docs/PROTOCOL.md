# Experimental protocols

The ten core sources are preserved without algorithm edits. Historical display labels and comments should be interpreted through the actual operations below.

## Source model and controls

The complete model uses 30 learned prototypes in a 256-dimensional space. They are latent representations, not validated disease-development stages.

- `Baseline (CLIP Linear)` in the component study is the **Projected CLIP control**: nonlinear image/text projections, normalized image representation and an auxiliary contrastive objective. It differs from the independent single-classifier CLIP linear probe in the frozen suite.
- `w/o Fuzzy Gating` is the **Static-edge variant**: the edge prior is uniform, but fuzzy memberships remain in pooling and auxiliary targets.
- `w/o Graph Reasoning` is the **Graph-free variant**: prototype pooling and residual readout remain, without inter-prototype messages.
- `Full FPG-GCL (Ours)` is the full feature-conditioned prototype graph model.

The original reverse contrastive term uses the transpose of the forward row-normalized affinity, without additional reverse row normalization. This is intentionally retained as pair weighting. Targets remain differentiable; no detach or replacement objective has been introduced.

The projected control passes normalized signed projection features to the affinity interface. Some target entries can therefore be negative. This is a structural possibility, not a measured frequency or proof that a particular recorded score is invalid. The archived experiments do not include a matched image-only cross-entropy control or an explicitly nonnegative-target control.

Source training uses seed 42 and source validation accuracy for checkpoint selection. Seed-reset positions and module-construction sequences differ across scripts, so identical shared initialization is not established merely by the seed value. The original runs do not establish paired multi-seed gains or fully isolated component effects.

## Internal and external evaluation

The internal test uses 15 source classes. External no-adaptation evaluation masks logits to known target classes already represented in the source taxonomy. It requires only target images, not target descriptions. It does not test unseen disease categories.

Five-shot adaptation chooses five support images per target class with a seed-42 shuffle. Projection weights are frozen, but `model.train()` updates projection batch-normalization running statistics. The final adapted epoch is evaluated on query images. Adapted weights and per-query predictions are not saved by the original script; the output consists of summary metrics.

No-adaptation evaluation uses all retained external images; adapted queries exclude support images. Their sizes are respectively 718/693 for WFD2020, 795/780 for MSWDD2022 and 699/684 for Bangladesh. Their numerical differences are not paired effects on identical evaluation images.

## Frozen-backbone comparison

Ten timm backbones and one CLIP backbone are frozen; their classification heads are trained on source train/valid data. Full FPG-GCL is evaluated from its existing source checkpoint, yielding 12 entries.

Reported head sizes exclude the frozen backbone, and the active full-model image head excludes its training text projection. These counts alone do not quantify total deployment cost. Original timm calls use `pretrained=True` without recording the resolved pretrained-weight revision. Record these identifiers and the actual package versions when conducting new runs.

## WFD2020 adaptation

The 45-epoch and 40-epoch programs initialize from the source checkpoints. They use three foreground/crop views and cache the first ten frozen CLIP visual transformer blocks.

The fixed-ratio program partitions 718 images into 574 training and 144 monitored images. It evaluates from epoch 15 and reports scores at the highest monitored macro F1. This is one exploratory stratified partition, not five-fold cross-validation or independent test selection, despite imprecise historical comments and console labels.

The projected control updates only the last visual block. Other variants update both of the last two blocks; feature fusion and the full-model compactness term also differ. A historical source comment about ensuring a more complex model's superiority is not a mathematical or empirical guarantee.

The scaling program uses 1%, 5%, 10%, 20%, 40%, 60%, 80% and 100% of the 574-image candidate pool: 5, 28, 57, 114, 229, 344, 459 and 574 images. The smallest subset omits mildew and Septoria. Independently drawn fractions are not guaranteed to be nested.

Scaling accuracy and macro F1 are recorded at the highest monitored macro F1. The original return statement exports final-epoch `bacc` rather than stored `best_bacc`, so saved balanced accuracy may correspond to another epoch. This behavior is preserved rather than silently changed. The 45-epoch and 40-epoch programs also differ in training duration and batch handling and are separate experimental realizations.

## Input and artifact availability

The inventory preserves retained images, classes, splits and hashes. It is not the full historical exclusion log or real plant/site grouping metadata. The exact original selection script and historical environment lock were not recovered.

Source checkpoints exist locally and can be imported, but are not bundled. Most comparator/target-adaptation fitted weights and complete per-image predictions were not saved by the original scripts. The launcher records source/environment metadata for new executions without claiming to recover those earlier artifacts.
