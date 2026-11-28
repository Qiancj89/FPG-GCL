# Data sources and retained-image restoration

The repository contains image identifiers, hashes, partition membership and generated descriptions. Raw images, feature caches and checkpoints are omitted. Dataset ownership and redistribution terms are independent of the model code license.

| Collection | Source | Paper / data DOI | Retained images |
|---|---|---|---:|
| Kaggle wheat stress collection | [Wheat Plant Diseases](https://www.kaggle.com/datasets/kushagra3204/wheat-plant-diseases); [dataset creator's project](https://github.com/kushagra3204/Plant-Disease-Monitoring) | No dataset DOI is asserted. Related wheat-stress study: [10.3389/fpls.2025.1523214](https://doi.org/10.3389/fpls.2025.1523214) | 10,764 |
| WFD2020 | [Dataset authors' website](https://wfd.sysbio.ru/index.html) | [10.3390/plants10081500](https://doi.org/10.3390/plants10081500) | 718 |
| MSWDD2022 | [Dataset-of-DAE-Mask](https://github.com/YcZhangSing/Dataset-of-DAE-Mask) | [10.1007/s11119-023-10093-x](https://doi.org/10.1007/s11119-023-10093-x) | 795 |
| Bangladesh | [Mendeley Data, version 1](https://data.mendeley.com/datasets/5gc7hwydwg/1) | [10.17632/5gc7hwydwg.1](https://doi.org/10.17632/5gc7hwydwg.1) | 699 |

Links were checked during packaging on 2026-11-28. The Kaggle page corresponds to the 15-class collection described by its creator; the exact archive version originally downloaded was not recorded in the inspected files. Confirm it against the retained manifest, not only its title or a later paper's reported counts. The related Chen et al. paper is not proof of the exact downloaded dataset version.

WFD access is subject to the authors' download form and terms. Its original images can carry multiple disease tags. This work uses the retained single-category subset in the manifest; restoring the manifest does not infer labels from all original tags. The Bangladesh source contains original, augmented and pre-split sections; the retained images originate from the original-image section, not a new combination of all sections.

## Retained partitions

| Dataset | Split | Images | Classes |
|---|---|---:|---:|
| Kaggle | train | 7,697 | 15 |
| Kaggle | valid | 1,549 | 15 |
| Kaggle | test | 1,518 | 15 |
| WFD2020 | external | 718 | 5 |
| MSWDD2022 | external | 795 | 3 |
| Bangladesh | external | 699 | 3 |

External class mappings are encoded in the retained manifest:

- WFD2020: leaf rust → brown rust; powdery mildew → mildew; healthy, Septoria and yellow rust retain their corresponding source categories.
- MSWDD2022: wheat scab → Fusarium head blight; wheat powdery mildew → mildew; wheat stripe rust → yellow rust. Yellow dwarf is outside the source taxonomy and is not included.
- Bangladesh: HealthyLeaf → healthy; LeafBlight → leaf blight; WheatBlast → blast. Other labels are not included.

JIC, NWRD, leafw and earlier rescue datasets are not part of this manuscript's external protocol and are not introduced by the release helpers.

## Manifest fields

`metadata/image_index.csv` retains the original row order, category, split, `group_id`, `image_id`, file size and SHA-256. Machine-specific `source_path` is replaced with `source_relative_path`, relative to the original raw `Dataset` root. `copied_path` is relative to the prepared `Dataset_v2` root.

Expected raw-root layout, illustrated by actual retained path patterns:

```text
RAW_ROOT/
  Kaggle data/train/Aphid/aphid_0.png
  wfd_dataset/<hash>.jpg
  MSWDD2022/wheat powdery mildew/img/0001.png
  Wheat Disease/Original Dataset/HealthyLeaf/HealthyLeaf_1.jpg
```

Download archives may unpack with an extra top-level folder. Inspect `source_relative_path` and arrange or point the raw root accordingly. Do not alter the retained labels or partitions merely to accommodate a different archive layout.

`group_id` is an archived identifier. It is not, by itself, evidence of a real plant, site or capture session. The release checker verifies that recorded IDs/hashes/groups do not cross the current dataset partitions. This is **not** a complete perceptual near-duplicate audit or proof of capture-level independence.

## What the new restoration helper does

`tools/prepare_data.py` reads the retained manifest, verifies file bytes and copies images under their recorded destination names. It can read either the raw source layout or an existing prepared `Dataset_v2`. It never edits raw input files, performs augmentation, chooses new train/test splits or silently excludes conflicting records. It refuses a mismatching existing destination.

Default restoration includes the archived generated descriptions. Only path fields are rebased to the new workspace; description text, row order and categories are retained. The public JSONL copies store the historical `image_abs_path` key as a repository-relative path to avoid committing a machine-specific drive path. Restoration converts that field to a valid path in the chosen local output directory.

The exact original preparation script, its complete exclusion reasons and counts, and plant/site/capture grouping metadata were not recovered. The restorer must not be cited as the script that originally made those selections. If those historical records are recovered, add them as a separate provenance update.
