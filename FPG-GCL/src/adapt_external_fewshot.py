import os
import json
import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from dataset import match_target_category
from model_fpg_gcl import FPG_GCL_Network
from evaluate_internal_test import AblationFPGNetwork, load_trained_model

# ================= 配置参数 =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_ID = "openai/clip-vit-base-patch32"
LABEL_MAP_PATH = "label_map.json"
OUTPUT_DIR = "./external_adaptation_results"

K_SHOT = 5               # 每类抽取用于域适应的样本数（可设为 5 或 10）
ADAPT_EPOCHS = 40        # 小样本微调轮数
ADAPT_LR = 5e-4          # 原型与分类头微调学习率
SEED = 42

EXTERNAL_DATASETS = {
    "WFD2020": "./Dataset_v2/WFD2020",
    "MSWDD2022": "./Dataset_v2/MSWDD2022",
    "Bangladesh": "./Dataset_v2/Bangladesh",
}

CHECKPOINTS = {
    "Baseline (CLIP Linear)": ("baseline", "./ablation_results_aligned/best_baseline.pth"),
    "w/o Fuzzy Gating":       ("no_fuzzy", "./ablation_results_aligned/best_no_fuzzy.pth"),
    "w/o Graph Reasoning":    ("no_graph", "./ablation_results_aligned/best_no_graph.pth"),
    "Full FPG-GCL (Ours)":    ("full",     "./ablation_results_aligned/best_full.pth"),
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SubsetImageDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, local_label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), torch.tensor(local_label, dtype=torch.long)


def split_support_and_query(root_dir: str, global_label_map: dict, k_shot: int = 5, seed: int = 42):
    """
    将外部数据集划分为 K-shot 支持集（用于微调）和剩余全部样本组成的查询测试集（用于评估）。
    同时建立局部连续标签映射 [0, C_ext - 1] 与全局标签 ID 列表。
    """
    rng = random.Random(seed)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    valid_cats = list(global_label_map.keys())
    root = Path(root_dir)

    by_class = {}
    for subdir in sorted([d for d in root.iterdir() if d.is_dir()]):
        matched_cat = match_target_category(subdir.name, valid_cats)
        if matched_cat not in global_label_map:
            continue
        imgs = sorted([str(p) for p in subdir.rglob("*") if p.suffix.lower() in valid_exts])
        if imgs:
            by_class[matched_cat] = imgs

    sorted_cats = sorted(by_class.keys())
    global_ids = [global_label_map[c] for c in sorted_cats]

    support_samples, query_samples = [], []
    for local_idx, cat in enumerate(sorted_cats):
        imgs = list(by_class[cat])
        rng.shuffle(imgs)
        n_sup = min(k_shot, max(1, len(imgs) // 2))
        for p in imgs[:n_sup]:
            support_samples.append((p, local_idx))
        for p in imgs[n_sup:]:
            query_samples.append((p, local_idx))

    return support_samples, query_samples, sorted_cats, global_ids


@torch.no_grad()
def extract_cached_features(samples, clip_backbone, processor):
    ds = SubsetImageDataset(samples, processor)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    feats, labels = [], []
    for px, y in loader:
        f = clip_backbone.get_image_features(pixel_values=px.to(DEVICE))
        feats.append(f)
        labels.append(y.to(DEVICE))
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def adapt_and_evaluate_variant(base_model, mode: str, sup_feats, sup_labels, qry_feats, qry_labels, global_ids):
    """
    在 K-shot 支持集上微调原型库、图推理模块与目标分类头，并在查询集上评估
    """
    model = copy.deepcopy(base_model).to(DEVICE)

    # 冻结底层特征投影，仅开放原型、图推理与分类头，防止小样本过拟合
    for param in model.img_proj.parameters():
        param.requires_grad = False
    if hasattr(model, "txt_proj"):
        for param in model.txt_proj.parameters():
            param.requires_grad = False

    # 用支持集类别中心初始化目标分类头权重，加速跨域对齐
    with torch.no_grad():
        _, z_sup = model(sup_feats)
        z_sup_norm = F.normalize(z_sup, p=2, dim=-1)
        num_ext_classes = len(global_ids)
        new_head = nn.Linear(z_sup.size(-1), num_ext_classes).to(DEVICE)
        for c in range(num_ext_classes):
            cls_mask = (sup_labels == c)
            if cls_mask.any():
                proto_c = F.normalize(z_sup_norm[cls_mask].mean(dim=0), p=2, dim=-1)
                new_head.weight[c].copy_(proto_c * 10.0)
                new_head.bias[c].zero_()
        model.classifier = nn.Sequential(nn.Dropout(0.2), new_head)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=ADAPT_LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ADAPT_EPOCHS, eta_min=1e-5)

    for _ in range(ADAPT_EPOCHS):
        model.train()
        logits, z_rep = model(sup_feats)
        loss_ce = F.cross_entropy(logits, sup_labels, label_smoothing=0.05)

        # 类内紧致度正则化（推动同类样本向对应原型聚拢）
        z_norm = F.normalize(z_rep, p=2, dim=-1)
        sim_mat = torch.matmul(z_norm, z_norm.T) / 0.1
        pos_mask = torch.eq(sup_labels.unsqueeze(1), sup_labels.unsqueeze(0)).float()
        pos_mask = pos_mask / pos_mask.sum(dim=1, keepdim=True)
        loss_supcon = -(pos_mask * F.log_softmax(sim_mat, dim=-1)).sum(dim=1).mean()

        loss = loss_ce + 0.3 * loss_supcon
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    # 在隔离的查询测试集上评估
    model.eval()
    with torch.no_grad():
        qry_logits, _ = model(qry_feats)
        preds = torch.argmax(qry_logits, dim=-1).cpu().numpy()
        targets = qry_labels.cpu().numpy()

    acc = accuracy_score(targets, preds) * 100
    f1 = f1_score(targets, preds, average="macro", zero_division=0) * 100
    bacc = balanced_accuracy_score(targets, preds) * 100
    return round(acc, 2), round(f1, 2), round(bacc, 2)


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    num_source_classes = len(label_map)

    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    clip_backbone = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
    clip_backbone.eval()

    # 预加载源域训练好的 4 个模型
    loaded_models = {}
    for display_name, (mode, ckpt_path) in CHECKPOINTS.items():
        if os.path.exists(ckpt_path):
            loaded_models[display_name] = (mode, load_trained_model(mode, ckpt_path, num_source_classes))

    results = {}

    for ext_name, ext_dir in EXTERNAL_DATASETS.items():
        if not os.path.exists(ext_dir):
            continue

        sup_samples, qry_samples, cats, global_ids = split_support_and_query(
            ext_dir, label_map, k_shot=K_SHOT, seed=SEED
        )
        print(f"\n================ 外部域自适应: [{ext_name}] ({K_SHOT}-Shot) ================")
        print(f"类别: {cats} | 支持集样本数: {len(sup_samples)} | 查询测试集样本数: {len(qry_samples)}")

        sup_feats, sup_labels = extract_cached_features(sup_samples, clip_backbone, processor)
        qry_feats, qry_labels = extract_cached_features(qry_samples, clip_backbone, processor)

        results[ext_name] = {}
        for display_name, (mode, base_model) in loaded_models.items():
            set_seed(SEED)
            acc, f1, bacc = adapt_and_evaluate_variant(
                base_model, mode, sup_feats, sup_labels, qry_feats, qry_labels, global_ids
            )
            results[ext_name][display_name] = {
                "Accuracy": acc,
                "Macro_F1": f1,
                "Balanced_Acc": bacc
            }
            print(f"  {display_name:<24} -> Query Acc: {acc:.2f}%, Macro F1: {f1:.2f}%, Balanced Acc: {bacc:.2f}%")

    out_json = os.path.join(OUTPUT_DIR, f"external_{K_SHOT}shot_adaptation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n外部自适应微调与推理全部完成！结果已保存至: {out_json}")


if __name__ == "__main__":
    main()