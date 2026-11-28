import os
import json
import random
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, TensorDataset
from transformers import CLIPModel, CLIPProcessor
import timm
from timm.data import resolve_data_config, create_transform
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from tqdm import tqdm

from dataset import match_target_category
from model_fpg_gcl import FPG_GCL_Network

# ================= 全局路径与训练超参数 =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
WEIGHT_DECAY = 1e-4

IMAGE_ROOT = "./Dataset_v2/Kaggle"
JSONL_DIR = "./Dataset_v2/Kaggle_multimodal_pairs_en"
LABEL_MAP_PATH = "label_map.json"
CLIP_ID = "openai/clip-vit-base-patch32"
OUR_BEST_CKPT = "./ablation_results_aligned/best_full.pth"
OUTPUT_DIR = "./evaluation_v2_results/frozen_baselines_11models"

EXTERNAL_DATASETS = {
    "MSWDD2022": "./Dataset_v2/MSWDD2022",
    "Bangladesh": "./Dataset_v2/Bangladesh",
}

# 10 个主流 timm 视觉骨干 + 1 个 CLIP Linear Probe = 11 个对比模型
TIMM_MODELS = {
    "ResNet-50":         "resnet50",
    "ResNet-101":        "resnet101",
    "DenseNet-121":      "densenet121",
    "EfficientNet-B0":   "efficientnet_b0",
    "EfficientNetV2-S":  "tf_efficientnetv2_s",
    "ConvNeXt-Tiny":     "convnext_tiny",
    "MobileNetV3-Large": "mobilenetv3_large_100",
    "ViT-Base/16":       "vit_base_patch16_224",
    "Swin-Tiny":         "swin_tiny_patch4_window7_224",
    "DeiT-Small/16":     "deit_small_patch16_224",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ================= 数据集样本路径读取 =================
def load_kaggle_split(jsonl_path: str, label_map: dict, image_root: str) -> list[tuple[str, int]]:
    valid_cats = list(label_map.keys())
    root = Path(image_root)
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            matched = match_target_category(item["category"], valid_cats)
            if matched not in label_map:
                continue
            p = Path(item.get("image_abs_path", ""))
            if not p.exists() and "image_rel_path" in item:
                p = root / item["image_rel_path"]
            if p.exists():
                samples.append((str(p), label_map[matched]))
    return samples


def load_external_folder(root_dir: str, label_map: dict) -> tuple[list[tuple[str, int]], list[int]]:
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    valid_cats = list(label_map.keys())
    root = Path(root_dir)
    samples = []
    for subdir in sorted([d for d in root.iterdir() if d.is_dir()]):
        matched = match_target_category(subdir.name, valid_cats)
        if matched not in label_map:
            continue
        label_id = label_map[matched]
        for img_path in sorted(subdir.rglob("*")):
            if img_path.suffix.lower() in valid_exts:
                samples.append((str(img_path), label_id))
    present_ids = sorted(list({s[1] for s in samples}))
    return samples, present_ids


class TransformImageDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform_fn):
        self.samples = samples
        self.transform_fn = transform_fn

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        return self.transform_fn(rgb), label


# ================= 特征提取工具（冻结主干一次性提取） =================
@torch.no_grad()
def extract_timm_features(backbone: nn.Module, transform_fn, samples: list[tuple[str, int]], desc: str):
    ds = TransformImageDataset(samples, transform_fn)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    feats, labels = [], []
    for px, y in tqdm(loader, desc=desc, leave=False):
        f = backbone(px.to(DEVICE))
        feats.append(f.cpu())
        labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def extract_clip_features(clip_model: CLIPModel, processor: CLIPProcessor, samples: list[tuple[str, int]], desc: str):
    def clip_tf(pil_img):
        return processor(images=pil_img, return_tensors="pt")["pixel_values"].squeeze(0)

    ds = TransformImageDataset(samples, clip_tf)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    feats, labels = [], []
    for px, y in tqdm(loader, desc=desc, leave=False):
        f = clip_model.get_image_features(pixel_values=px.to(DEVICE))
        feats.append(f.cpu())
        labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


# ================= 线性分类头训练与全基准评估 =================
def train_linear_head_and_eval(
    feat_dim: int,
    num_classes: int,
    train_data: tuple[torch.Tensor, torch.Tensor],
    valid_data: tuple[torch.Tensor, torch.Tensor],
    test_data: tuple[torch.Tensor, torch.Tensor],
    ext_datasets_data: dict,
    seed: int = 42
):
    set_seed(seed)
    classifier = nn.Linear(feat_dim, num_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(*train_data), batch_size=BATCH_SIZE, shuffle=True)
    val_x, val_y = valid_data[0].to(DEVICE), valid_data[1].to(DEVICE)

    best_val_acc = -1.0
    best_weights = None

    for _ in range(EPOCHS):
        classifier.train()
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(classifier(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        classifier.eval()
        with torch.no_grad():
            val_preds = torch.argmax(classifier(val_x), dim=-1)
            val_acc = (val_preds == val_y).float().mean().item()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_weights = {k: v.cpu().clone() for k, v in classifier.state_dict().items()}

    classifier.load_state_dict(best_weights)
    classifier.eval()

    results = {}
    with torch.no_grad():
        # 1. Kaggle 内部独立测试集评估
        tx, ty = test_data[0].to(DEVICE), test_data[1].numpy()
        t_preds = torch.argmax(classifier(tx), dim=-1).cpu().numpy()
        results["Kaggle_Acc"] = round(accuracy_score(ty, t_preds) * 100, 2)
        results["Kaggle_F1"] = round(f1_score(ty, t_preds, average="macro", zero_division=0) * 100, 2)
        results["Kaggle_BAcc"] = round(balanced_accuracy_score(ty, t_preds) * 100, 2)

        # 2. 外部测试集零样本评估（目标类别空间掩码对齐）
        for ext_name, (ex, ey_tensor, allowed_ids) in ext_datasets_data.items():
            logits = classifier(ex.to(DEVICE))
            mask = torch.full_like(logits, float("-inf"))
            mask[:, allowed_ids] = 0.0
            e_preds = torch.argmax(logits + mask, dim=-1).cpu().numpy()
            ey = ey_tensor.numpy()
            results[f"{ext_name}_Acc"] = round(accuracy_score(ey, e_preds) * 100, 2)
            results[f"{ext_name}_F1"] = round(f1_score(ey, e_preds, average="macro", zero_division=0) * 100, 2)

    trainable_params = sum(p.numel() for p in classifier.parameters())
    return results, trainable_params


@torch.no_grad()
def evaluate_our_fpg_gcl(
    clip_model: CLIPModel,
    num_classes: int,
    test_clip_data: tuple[torch.Tensor, torch.Tensor],
    ext_clip_data: dict
):
    """同步评估已训练好的 Full FPG-GCL (Ours) 以便在同一表格中直接对比"""
    model = FPG_GCL_Network(
        visual_in_dim=512,
        text_in_dim=512,
        proj_dim=256,
        num_classes=num_classes,
        num_prototypes=num_classes * 2,
        dropout_rate=0.3
    ).to(DEVICE)
    ckpt = torch.load(OUR_BEST_CKPT, map_location=DEVICE)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    results = {}
    tx, ty = test_clip_data[0].to(DEVICE), test_clip_data[1].numpy()
    logits, _ = model(tx)
    t_preds = torch.argmax(logits, dim=-1).cpu().numpy()
    results["Kaggle_Acc"] = round(accuracy_score(ty, t_preds) * 100, 2)
    results["Kaggle_F1"] = round(f1_score(ty, t_preds, average="macro", zero_division=0) * 100, 2)
    results["Kaggle_BAcc"] = round(balanced_accuracy_score(ty, t_preds) * 100, 2)

    for ext_name, (ex, ey_tensor, allowed_ids) in ext_clip_data.items():
        e_logits, _ = model(ex.to(DEVICE))
        mask = torch.full_like(e_logits, float("-inf"))
        mask[:, allowed_ids] = 0.0
        e_preds = torch.argmax(e_logits + mask, dim=-1).cpu().numpy()
        ey = ey_tensor.numpy()
        results[f"{ext_name}_Acc"] = round(accuracy_score(ey, e_preds) * 100, 2)
        results[f"{ext_name}_F1"] = round(f1_score(ey, e_preds, average="macro", zero_division=0) * 100, 2)

    # 统计推理阶段可训练模块参数量（排除 txt_proj 与冻结 CLIP）
    trainable_p = sum(
        p.numel() for name, p in model.named_parameters() if not name.startswith("txt_proj")
    )
    total_p = sum(p.numel() for p in clip_model.parameters()) + trainable_p
    return results, trainable_p, total_p


# ================= 主程序入口 =================
def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    num_classes = len(label_map)

    print("1. 正在加载 Dataset_v2/Kaggle 训练/验证/测试集与外部测试集路径...")
    train_samples = load_kaggle_split(os.path.join(JSONL_DIR, "train_pairs.jsonl"), label_map, IMAGE_ROOT)
    valid_samples = load_kaggle_split(os.path.join(JSONL_DIR, "valid_pairs.jsonl"), label_map, IMAGE_ROOT)
    test_samples = load_kaggle_split(os.path.join(JSONL_DIR, "test_pairs.jsonl"), label_map, IMAGE_ROOT)

    ext_samples_dict = {}
    for ext_name, ext_dir in EXTERNAL_DATASETS.items():
        if os.path.exists(ext_dir):
            ext_samples_dict[ext_name] = load_external_folder(ext_dir, label_map)

    print(f"Kaggle 划分 -> Train: {len(train_samples)}, Valid: {len(valid_samples)}, Test: {len(test_samples)}")
    for k, (s, ids) in ext_samples_dict.items():
        print(f"外部测试集 [{k}] -> 样本数: {len(s)}, 类别数: {len(ids)}")

    all_summary = {}

    # 2. 依次运行 10 个 timm 冻结主干模型
    for display_name, timm_id in TIMM_MODELS.items():
        print(f"\n>>> 正在评估冻结主干: [{display_name}] ({timm_id})")
        backbone = timm.create_model(timm_id, pretrained=True, num_classes=0).to(DEVICE)
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.eval()

        total_backbone_params = sum(p.numel() for p in backbone.parameters())
        config = resolve_data_config({}, model=backbone)
        transform_fn = create_transform(**config, is_training=False)

        train_data = extract_timm_features(backbone, transform_fn, train_samples, f"[{display_name}] Train")
        valid_data = extract_timm_features(backbone, transform_fn, valid_samples, f"[{display_name}] Valid")
        test_data = extract_timm_features(backbone, transform_fn, test_samples, f"[{display_name}] Test")

        ext_data = {}
        for ext_name, (e_samples, allowed_ids) in ext_samples_dict.items():
            ef, el = extract_timm_features(backbone, transform_fn, e_samples, f"[{display_name}] {ext_name}")
            ext_data[ext_name] = (ef, el, allowed_ids)

        feat_dim = train_data[0].shape[1]
        metrics, trainable_p = train_linear_head_and_eval(
            feat_dim, num_classes, train_data, valid_data, test_data, ext_data, seed=SEED
        )

        total_p = total_backbone_params + trainable_p
        metrics["Trainable_M"] = round(trainable_p / 1e6, 4)
        metrics["Param_Ratio_%"] = round((trainable_p / total_p) * 100, 2)
        all_summary[display_name] = metrics

        print(
            f"    完成 -> Kaggle Acc: {metrics['Kaggle_Acc']:.2f}% (F1: {metrics['Kaggle_F1']:.2f}%) | "
            f"MSWDD F1: {metrics.get('MSWDD2022_F1', 0):.2f}% | Bangladesh F1: {metrics.get('Bangladesh_F1', 0):.2f}%"
        )
        del backbone
        torch.cuda.empty_cache()

    # 3. 评估 CLIP-ViT-B/32 Linear Probe 与 Full FPG-GCL (Ours)
    print(f"\n>>> 正在评估多模态主干: [CLIP-ViT-B/32 Linear Probe] & [Full FPG-GCL (Ours)]")
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    clip_model = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_model.eval()

    clip_total_params = sum(p.numel() for p in clip_model.parameters())
    train_clip = extract_clip_features(clip_model, processor, train_samples, "[CLIP] Train")
    valid_clip = extract_clip_features(clip_model, processor, valid_samples, "[CLIP] Valid")
    test_clip = extract_clip_features(clip_model, processor, test_samples, "[CLIP] Test")

    ext_clip = {}
    for ext_name, (e_samples, allowed_ids) in ext_samples_dict.items():
        ef, el = extract_clip_features(clip_model, processor, e_samples, f"[CLIP] {ext_name}")
        ext_clip[ext_name] = (ef, el, allowed_ids)

    lp_metrics, lp_train_p = train_linear_head_and_eval(
        512, num_classes, train_clip, valid_clip, test_clip, ext_clip, seed=SEED
    )
    lp_metrics["Trainable_M"] = round(lp_train_p / 1e6, 4)
    lp_metrics["Param_Ratio_%"] = round((lp_train_p / (clip_total_params + lp_train_p)) * 100, 2)
    all_summary["CLIP-ViT-B/32 (Linear)"] = lp_metrics

    if os.path.exists(OUR_BEST_CKPT):
        our_metrics, our_train_p, our_total_p = evaluate_our_fpg_gcl(
            clip_model, num_classes, test_clip, ext_clip
        )
        our_metrics["Trainable_M"] = round(our_train_p / 1e6, 4)
        our_metrics["Param_Ratio_%"] = round((our_train_p / our_total_p) * 100, 2)
        all_summary["Full FPG-GCL (Ours)"] = our_metrics

    # 4. 保存结果并打印最终论文三线大表
    out_json = os.path.join(OUTPUT_DIR, "frozen_11models_benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 124)
    header = (
        f"{'Model Architecture':<23} | {'Trainable(M)':<12} | {'Ratio':<7} | "
        f"{'Kaggle Acc':<10} | {'Kaggle F1':<10} | {'MSWDD Acc':<10} | {'MSWDD F1':<9} | "
        f"{'Bangla Acc':<10} | {'Bangla F1':<9}"
    )
    print(header)
    print("-" * 124)
    for name, m in all_summary.items():
        print(
            f"{name:<23} | {m['Trainable_M']:<12.4f} | {m['Param_Ratio_%']:<6.2f}% | "
            f"{m['Kaggle_Acc']:<10.2f} | {m['Kaggle_F1']:<10.2f} | "
            f"{m.get('MSWDD2022_Acc', 0):<10.2f} | {m.get('MSWDD2022_F1', 0):<9.2f} | "
            f"{m.get('Bangladesh_Acc', 0):<10.2f} | {m.get('Bangladesh_F1', 0):<9.2f}"
        )
    print("=" * 124)
    print(f"\n全部 11 个基线模型与 Full FPG-GCL 评估完成！完整 JSON 已保存至: {out_json}")


if __name__ == "__main__":
    main()