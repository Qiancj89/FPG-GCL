# 小麦胁迫识别 FPG-GCL 实验代码

本目录保留数据准备、模型、训练、消融、内部与外部评估、少样本适应和WFD2020比例实验。`src/` 的10个核心文件与原项目文件逐字节一致，保留已经确定的原模型和原损失设计。

实验输出的指标JSON、分类报告和运行日志仍由训练/评估脚本保存。完整顺序见 [执行说明](docs/EXECUTION_ORDER.md)，文件用途见 [代码清单](docs/CODE_INVENTORY.md)。

## 目录

```text
src/          原始实验代码，共10个Python文件
run.py        统一执行入口和环境记录
tools/        数据恢复、数据检查、已有权重导入工具
commands/     01-09编号的独立CMD脚本
configs/      实验顺序、依赖和设置说明
metadata/     图片清单、类别/划分统计、原图文描述及哈希记录
docs/         数据来源、运行步骤和实验协议说明
```

## 当前CMD环境的准备操作

```cmd
cd /d "F:\other\FPG-GCL-GitHub"
python run.py --list
```

优先使用已完成实验的 `(pytorch)` 环境。若使用新环境，先安装与显卡匹配的PyTorch和torchvision，再安装其他依赖：

```cmd
python -m pip install -r requirements.txt
python -m pip check
```

原实验环境的完整版本记录尚未恢复；依赖文件是候选兼容范围，不是原环境锁定文件。

## 数据与已有权重

复制当前已准备的数据至仓库的独立目录：

```cmd
python tools/prepare_data.py --prepared-root "F:\other\Dataset_v2" --dry-run
python tools/prepare_data.py --prepared-root "F:\other\Dataset_v2"
python tools/check_data.py --checksums
```

`--dry-run` 只检查路径和文件大小，不复制图片。实际复制会核对SHA-256并恢复原图文描述；原数据不变。恢复工具依据现有图片清单运行，不重新划分数据、不新增数据清洗规则，也不冒充历史筛除脚本。

如需从原下载目录恢复，将 `--prepared-root` 改为 `--raw-root "F:\other\Dataset"`，原目录层级需符合清单中的 `source_relative_path`。

复用已经完成的4个源域模型权重：

```cmd
python tools/import_checkpoints.py --from-dir "F:\other\ablation_results_aligned" --dry-run
python tools/import_checkpoints.py --from-dir "F:\other\ablation_results_aligned"
```

权重只复制到仓库本地的 `ablation_results_aligned`，不加载、不推理，也不会被Git纳入。已有权重时可跳过对应源域训练。

## 按顺序执行实验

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

1. `describe`：Qwen生成描述；已恢复归档描述时跳过。重新生成时需额外安装 `requirements-vlm.txt`，原代码要求CUDA。
2. `train_full`：完整模型的源域训练。
3. `train_ablation`：三个消融配置的源域训练。
4. `evaluate`：内部测试及三个外部数据集的无目标标注适应评估。
5. `frozen_baselines`：11个冻结主干分类头训练及完整模型比较。
6. `fewshot`：三个外部数据集的5-shot适应与查询集评估。
7. `wfd45`：WFD2020固定训练比例、45轮的骨干适应实验。
8. `wfd_scaling`：WFD2020八种训练池比例、每种40轮的实验。

每条命令可加 `--dry-run` 查看前置条件，不导入模型、不执行训练或推理：

```cmd
python run.py wfd_scaling --dry-run
```

`commands/` 中提供了相应的编号CMD文件，每个文件只执行自己的步骤，不会自动连续启动全部实验。源文件中的超参数保持原样；`configs/experiment_protocol.json` 仅记录设置，不是覆盖参数的配置开关。

## 结果保存与重复实验

源域权重、内部/外部指标及目标适应指标按原文件名保存至 `ablation_results_aligned`、`evaluation_v2_results` 和 `external_adaptation_results`。`run_metadata` 额外记录新运行的环境版本及代码哈希。

原脚本可能覆盖同一工作目录的旧指标或最佳权重。需要保留多次实验时，使用 `--work-dir "独立工作目录"`，并在该目录准备相同的相对输入结构。两个WFD2020程序共用中间特征缓存；只有图片顺序、预处理和CLIP权重一致时才可复用，更换协议时使用新工作目录。

发布前可在实际训练环境保存版本：

```cmd
python -m pip freeze > environment_training.txt
python -m pip check > pip_check.txt
```

检查本机路径后再决定纳入Git。数据来源及原记录缺失情况见 [数据说明](docs/DATA.md)，当前实验的解释边界见 [协议说明](docs/PROTOCOL.md)。代码许可证和真实作者信息仍需作者填写。
