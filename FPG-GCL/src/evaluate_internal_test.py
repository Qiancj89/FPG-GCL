import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report
from tqdm import tqdm

from dataset import clean_string, match_target_category
from model_fpg_gcl import FPG_GCL_Network, FuzzyPrototypeLayer, FuzzyPrototypeGraphReasoning

# ================= 配置路径 =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_ID = "openai/clip-vit-base-patch32"
LABEL_MAP_PATH = "label_map.json"
IMAGE_ROOT = "./Dataset_v2/Kaggle"
KAGGLE_TEST_JSONL = "./Dataset_v2/Kaggle_multimodal_pairs_en/test_pairs.jsonl"
OUTPUT_DIR = "./evaluation_v2_results"
BATCH_SIZE = 64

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


# ================= 消融变体结构定义 =================
class AblationFPGNetwork(nn.Module):
    def __init__(
        self,
        mode: str = "baseline",
        visual_in_dim: int = 512,
        text_in_dim: int = 512,
        proj_dim: int = 256,
        num_classes: int = 15,
        num_prototypes: int = 30,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.mode = mode
        self.img_proj = nn.Sequential(
            nn.Linear(visual_in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, proj_dim)
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(text_in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, proj_dim)
        )

        if self.mode == "no_graph":
            self.fuzzy_layer = FuzzyPrototypeLayer(feat_dim=proj_dim, num_prototypes=num_prototypes)
            self.readout_proj = nn.Sequential(
                nn.Linear(proj_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(proj_dim, proj_dim)
            )
            self.out_norm = nn.LayerNorm(proj_dim)
            self.res_scale = nn.Parameter(torch.tensor(0.25))
        elif self.mode == "no_fuzzy":
            self.fuzzy_layer = FuzzyPrototypeLayer(feat_dim=proj_dim, num_prototypes=num_prototypes)
            self.graph_reasoning = FuzzyPrototypeGraphReasoning(feat_dim=proj_dim, num_prototypes=num_prototypes)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, num_classes)
        )

    def forward(self, img_feat: torch.Tensor):
        z = self.img_proj(img_feat)
        if self.mode == "baseline":
            z_out = F.normalize(z, p=2, dim=-1)
        elif self.mode == "no_graph":
            z_norm, mu, _ = self.fuzzy_layer(z)
            proto_norm = F.normalize(self.fuzzy_layer.prototypes, p=2, dim=-1)
            pooled = torch.matmul(mu, proto_norm)
            z_out = self.out_norm(z_norm + self.res_scale * self.readout_proj(pooled))
        elif self.mode == "no_fuzzy":
            z_norm, mu, log_mu = self.fuzzy_layer(z)
            uniform_log_mu = torch.zeros_like(log_mu)
            z_out = self.graph_reasoning(z_norm, self.fuzzy_layer.prototypes, mu, uniform_log_mu)
        logits = self.classifier(z_out)
        return logits, z_out


# ================= 轻量级纯图像数据集（跳过冗余文本分词） =================
class FastImageDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], processor: CLIPProcessor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), label


def load_kaggle_test_samples(jsonl_path: str, label_map: dict, image_root: str):
    valid_cats = list(label_map.keys())
    root = Path(image_root)
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            matched_cat = match_target_category(item["category"], valid_cats)
            if matched_cat not in label_map:
                continue
            p = Path(item.get("image_abs_path", ""))
            if not p.exists() and "image_rel_path" in item:
                p = root / item["image_rel_path"]
            if p.exists():
                samples.append((str(p), label_map[matched_cat]))
    return samples


def load_external_folder_samples(root_dir: str, label_map: dict):
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    valid_cats = list(label_map.keys())
    root = Path(root_dir)
    samples = []
    for subdir in sorted([d for d in root.iterdir() if d.is_dir()]):
        matched_cat = match_target_category(subdir.name, valid_cats)
        if matched_cat not in label_map:
            print(f"[警告] {root.name} 子文件夹 '{subdir.name}' 未匹配到 label_map，已跳过。")
            continue
        label_id = label_map[matched_cat]
        for img_path in sorted(subdir.rglob("*")):
            if img_path.suffix.lower() in valid_exts:
                samples.append((str(img_path), label_id))
    present_ids = sorted(list({s[1] for s in samples}))
    return samples, present_ids


@torch.no_grad()
def extract_clip_features_once(samples, clip_backbone, processor, desc="Extracting"):
    """一次性提取并缓存所有图像特征，避免多模型重复读取磁盘"""
    ds = FastImageDataset(samples, processor)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    all_feats, all_labels = [], []
    for px, labels in tqdm(loader, desc=desc):
        feat = clip_backbone.get_image_features(pixel_values=px.to(DEVICE))
        all_feats.append(feat.cpu())
        all_labels.append(labels)
    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0).numpy()


def load_trained_model(mode: str, ckpt_path: str, num_classes: int):
    if mode == "full":
        model = FPG_GCL_Network(
            visual_in_dim=512,
            text_in_dim=512,
            proj_dim=256,
            num_classes=num_classes,
            num_prototypes=num_classes * 2,
            dropout_rate=0.3
        ).to(DEVICE)
    else:
        model = AblationFPGNetwork(
            mode=mode,
            visual_in_dim=512,
            text_in_dim=512,
            proj_dim=256,
            num_classes=num_classes,
            num_prototypes=num_classes * 2,
            dropout_rate=0.3
        ).to(DEVICE)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.no_grad()
def evaluate_cached_features(model, cached_feats: torch.Tensor, targets: np.ndarray, allowed_class_ids=None):
    all_preds = []
    for i in range(0, len(cached_feats), BATCH_SIZE):
        feat_batch = cached_feats[i:i + BATCH_SIZE].to(DEVICE)
        logits, _ = model(feat_batch)
        if allowed_class_ids is not None:
            mask = torch.full_like(logits, float("-inf"))
            mask[:, allowed_class_ids] = 0.0
            logits = logits + mask
        all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())

    y_pred = np.array(all_preds)
    acc = accuracy_score(targets, y_pred) * 100
    f1 = f1_score(targets, y_pred, average="macro", zero_division=0) * 100
    bacc = balanced_accuracy_score(targets, y_pred) * 100
    return acc, f1, bacc, targets, y_pred


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    inv_label_map = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)

    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    clip_backbone = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
    clip_backbone.eval()

    # 1. 一次性提取内部测试集特征
    kaggle_samples = load_kaggle_test_samples(KAGGLE_TEST_JSONL, label_map, IMAGE_ROOT)
    print(f"内部 Kaggle 测试集样本数: {len(kaggle_samples)}, 类别数: {num_classes}", flush=True)
    kaggle_feats, kaggle_targets = extract_clip_features_once(
        kaggle_samples, clip_backbone, processor, desc="[1/4] 提取 Kaggle 特征"
    )

    # 2. 一次性提取外部测试集特征
    external_cached = {}
    for idx, (ext_name, ext_dir) in enumerate(EXTERNAL_DATASETS.items(), start=2):
        if os.path.exists(ext_dir):
            samples, present_ids = load_external_folder_samples(ext_dir, label_map)
            matched_names = [inv_label_map[i] for i in present_ids]
            print(f"外部测试集 [{ext_name}]: 样本数 = {len(samples)}, 匹配类别 = {matched_names}", flush=True)
            feats, targets = extract_clip_features_once(
                samples, clip_backbone, processor, desc=f"[{idx}/4] 提取 {ext_name} 特征"
            )
            external_cached[ext_name] = (feats, targets, present_ids)

    # 3. 极速评估所有模型权重
    summary = {}
    for display_name, (mode, ckpt_path) in CHECKPOINTS.items():
        if not os.path.exists(ckpt_path):
            print(f"[跳过] 未找到权重: {ckpt_path}")
            continue

        model = load_trained_model(mode, ckpt_path, num_classes)
        summary[display_name] = {}

        k_acc, k_f1, k_bacc, y_true, y_pred = evaluate_cached_features(
            model, kaggle_feats, kaggle_targets
        )
        summary[display_name]["Kaggle_Internal"] = {
            "Accuracy": round(k_acc, 2),
            "Macro_F1": round(k_f1, 2),
            "Balanced_Acc": round(k_bacc, 2)
        }

        if mode == "full":
            target_names = [inv_label_map[i] for i in range(num_classes)]
            report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
            with open(os.path.join(OUTPUT_DIR, "kaggle_full_classification_report.txt"), "w", encoding="utf-8") as f:
                f.write(report)

        for ext_name, (ext_feats, ext_targets, allowed_ids) in external_cached.items():
            e_acc, e_f1, e_bacc, _, _ = evaluate_cached_features(
                model, ext_feats, ext_targets, allowed_class_ids=allowed_ids
            )
            summary[display_name][f"{ext_name}_ZeroShot"] = {
                "Accuracy": round(e_acc, 2),
                "Macro_F1": round(e_f1, 2),
                "Balanced_Acc": round(e_bacc, 2)
            }

    with open(os.path.join(OUTPUT_DIR, "internal_and_zeroshot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 105)
    print(f"{'Model Variant':<24} | {'Kaggle Acc':<10} | {'Kaggle F1':<10} | {'WFD2020 F1':<10} | {'MSWDD F1':<10} | {'Bangladesh F1':<13}")
    print("-" * 105)
    for name, res in summary.items():
        k_acc = res["Kaggle_Internal"]["Accuracy"]
        k_f1 = res["Kaggle_Internal"]["Macro_F1"]
        w_f1 = res.get("WFD2020_ZeroShot", {}).get("Macro_F1", 0.0)
        m_f1 = res.get("MSWDD2022_ZeroShot", {}).get("Macro_F1", 0.0)
        b_f1 = res.get("Bangladesh_ZeroShot", {}).get("Macro_F1", 0.0)
        print(f"{name:<24} | {k_acc:<10.2f} | {k_f1:<10.2f} | {w_f1:<10.2f} | {m_f1:<10.2f} | {b_f1:<13.2f}")
    print("=" * 105)


if __name__ == "__main__":
    main()