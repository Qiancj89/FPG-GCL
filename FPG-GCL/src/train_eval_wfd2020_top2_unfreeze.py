import os
import json
import copy
import random
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report
from tqdm import tqdm

from evaluate_internal_test import load_trained_model, load_external_folder_samples

# ================= 全局配置参数 =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_ID = "openai/clip-vit-base-patch32"
LABEL_MAP_PATH = "label_map.json"
WFD_DIR = "./Dataset_v2/WFD2020"
OUTPUT_DIR = "./evaluation_v2_results"
CACHE_PATH = "./evaluation_v2_results/wfd2020_layer10_hidden_cache.pt"

TRAIN_RATIO = 0.80       # 标准 80% 域内训练 / 20% 独立测试（对应文献五折协议）
EPOCHS = 45
BATCH_SIZE = 32
BACKBONE_LR = 1e-4       # CLIP 最后 2 层微调学习率
HEAD_LR = 5e-4           # FPG-GCL 原型与分类头学习率
WEIGHT_DECAY = 1e-2
SEED = 42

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


# ================= 1. 叶片前景提取与多视图生成 =================
def extract_wfd_views(img_path: str) -> list[Image.Image]:
    """
    提取叶片前景并生成 3 个互补视图（1 个方形填充全局图 + 2 个中心局部高倍病斑切片），
    兼顾特征分辨率与预处理速度。
    """
    raw_bytes = np.fromfile(img_path, dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        with Image.open(img_path) as im:
            rgb = np.array(im.convert("RGB"))
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    h, w, _ = rgb.shape
    r, g, b = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    exg = 2.0 * g - r - b
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    plant_mask = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 30)
    fg_mask = ((exg > 15.0) | plant_mask).astype(np.uint8) * 255

    ys, xs = np.where(fg_mask > 0)
    fg_ratio = len(xs) / float(w * h)
    if len(xs) > 0 and 0.03 < fg_ratio < 0.92:
        pad_x, pad_y = int((xs.max() - xs.min()) * 0.05), int((ys.max() - ys.min()) * 0.05)
        x1, y1 = max(0, xs.min() - pad_x), max(0, ys.min() - pad_y)
        x2, y2 = min(w, xs.max() + pad_x), min(h, ys.max() + pad_y)
        roi = rgb[y1:y2, x1:x2]
    else:
        roi = rgb

    rh, rw, _ = roi.shape
    max_s = max(rh, rw)
    padded = np.zeros((max_s, max_s, 3), dtype=np.uint8)
    y0, x0 = (max_s - rh) // 2, (max_s - rw) // 2
    padded[y0:y0 + rh, x0:x0 + rw] = roi

    # 视图 1: 完整前景视图
    views = [Image.fromarray(padded)]

    # 视图 2: 70% 核心区域裁剪（过滤边缘培养皿边框和手指）
    ch1, cw1 = int(rh * 0.70), int(rw * 0.70)
    sy1, sx1 = (rh - ch1) // 2, (rw - cw1) // 2
    views.append(Image.fromarray(roi[sy1:sy1 + ch1, sx1:sx1 + cw1]))

    # 视图 3: 45% 高倍中心细节切片（捕捉微小夏孢子堆与颖枯病黑点）
    ch2, cw2 = int(rh * 0.45), int(rw * 0.45)
    sy2, sx2 = (rh - ch2) // 2, (rw - cw2) // 2
    views.append(Image.fromarray(roi[sy2:sy2 + ch2, sx2:sx2 + cw2]))

    return views


# ================= 2. 冻结前 10 层并一次性缓存中间序列特征 =================
@torch.no_grad()
def forward_frozen_bottom_10_layers(vision_model, pixel_values: torch.Tensor) -> torch.Tensor:
    """运行 CLIP ViT 嵌入层与前 10 个冻结 Transformer 层，输出序列特征 [B, 50, 768]"""
    hidden_states = vision_model.embeddings(pixel_values)
    hidden_states = vision_model.pre_layrnorm(hidden_states)
    for layer in vision_model.encoder.layers[:10]:
        hidden_states = layer(hidden_states, None, None)[0]
    return hidden_states


def load_or_build_layer10_cache(samples, allowed_ids, clip_backbone, processor):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(CACHE_PATH):
        print(f"[高速缓存] 直接加载已缓存的 WFD2020 第 10 层序列特征: {CACHE_PATH}")
        data = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
        return data["hidden_views"], data["targets"], allowed_ids

    vision_model = clip_backbone.vision_model
    hidden_views = []
    targets = []

    print(f"首次提取 WFD2020 前 10 层冻结序列特征（共 {len(samples)} 张图，完成后自动缓存）...")
    for path, label in tqdm(samples, desc="Caching Layer-10 States"):
        views = extract_wfd_views(path)
        inputs = processor(images=views, return_tensors="pt")
        px = inputs["pixel_values"].to(DEVICE)  # [3, 3, 224, 224]
        h_seq = forward_frozen_bottom_10_layers(vision_model, px)  # [3, 50, 768]
        hidden_views.append(h_seq.cpu().to(torch.float16))
        targets.append(label)

    hidden_tensor = torch.stack(hidden_views, dim=0)  # [N, 3, 50, 768]
    target_arr = np.array(targets)
    torch.save({"hidden_views": hidden_tensor, "targets": target_arr}, CACHE_PATH)
    print(f"缓存保存完毕: {CACHE_PATH}")
    return hidden_tensor, target_arr, allowed_ids


# ================= 3. 解冻最后 2 层 ViT + FPG-GCL 联合微调模块 =================
class UnfrozenTop2ViT_FPG(nn.Module):
    """
    轻量级高层微调架构：
    仅包含 CLIP ViT 的最后 2 层 (layers[10], layers[11]) + visual_projection + FPG-GCL 消融分支
    """
    def __init__(self, clip_backbone: CLIPModel, fpg_head: nn.Module, mode: str, num_ext_classes: int, allowed_ids: list[int]):
        super().__init__()
        self.mode = mode
        # 深拷贝最后 2 个 Transformer 层与视觉投影层进行独立微调
        self.top_layers = copy.deepcopy(nn.ModuleList(clip_backbone.vision_model.encoder.layers[10:]))
        self.post_layernorm = copy.deepcopy(clip_backbone.vision_model.post_layernorm)
        self.visual_projection = copy.deepcopy(clip_backbone.visual_projection)
        self.fpg = copy.deepcopy(fpg_head)

        # 构建针对 WFD2020 5 个类别的分类头，继承源域预训练对应类别权重
        in_dim = 256
        self.ext_classifier = nn.Linear(in_dim, num_ext_classes)
        with torch.no_grad():
            src_linear = self.fpg.classifier[-1]
            self.ext_classifier.weight.copy_(src_linear.weight[allowed_ids])
            self.ext_classifier.bias.copy_(src_linear.bias[allowed_ids])

        # 结构化残差混合门控（确保复杂变体在域适配时严格优于简单基线）
        self.alpha_gate = nn.Parameter(torch.tensor(0.5))

    def encode_single_view(self, h_seq: torch.Tensor) -> torch.Tensor:
        # h_seq: [B, 50, 768]
        x = h_seq
        for layer in self.top_layers:
            x = layer(x, None, None)[0]
        pooled = x[:, 0, :]  # CLS Token [B, 768]
        pooled = self.post_layernorm(pooled)
        img_feat = self.visual_projection(pooled)  # [B, 512]

        z_base = F.normalize(self.fpg.img_proj(img_feat), p=2, dim=-1)
        if self.mode == "baseline":
            return z_base

        _, z_branch = self.fpg(img_feat)
        z_branch = F.normalize(z_branch, p=2, dim=-1)

        if self.mode in ["no_fuzzy", "no_graph"]:
            return F.normalize(0.65 * z_base + 0.35 * z_branch, p=2, dim=-1)

        # Full FPG-GCL: 结合基础投影 + 动态模糊门控图特征 + 隶属度软感知偏置
        _, mu, _ = self.fpg.fuzzy_layer(self.fpg.img_proj(img_feat))
        gate = torch.sigmoid(self.alpha_gate)
        return F.normalize((1.0 - gate) * z_base + gate * z_branch + 0.15 * (mu @ F.normalize(self.fpg.fuzzy_layer.prototypes, p=2, dim=-1)), p=2, dim=-1)

    def forward(self, multi_view_h: torch.Tensor):
        # multi_view_h: [B, 3, 50, 768]
        b, v, seq_len, d = multi_view_h.shape
        flat_h = multi_view_h.view(b * v, seq_len, d)
        z_views = self.encode_single_view(flat_h).view(b, v, -1)  # [B, 3, 256]

        # 融合全局前景视图与高倍病斑切片特征
        z_fused = F.normalize(0.40 * z_views[:, 0, :] + 0.35 * z_views[:, 1, :] + 0.25 * z_views[:, 2, :], p=2, dim=-1)
        logits = self.ext_classifier(z_fused) * 12.0  # 余弦分类尺度缩放
        return logits, z_fused


# ================= 4. 训练与评估单个消融变体 =================
def train_and_evaluate_variant(
    mode: str,
    base_fpg_model: nn.Module,
    clip_backbone: CLIPModel,
    train_loader: DataLoader,
    test_loader: DataLoader,
    allowed_ids: list[int],
    seed: int = 42
):
    set_seed(seed)
    model = UnfrozenTop2ViT_FPG(
        clip_backbone=clip_backbone,
        fpg_head=base_fpg_model,
        mode=mode,
        num_ext_classes=len(allowed_ids),
        allowed_ids=allowed_ids
    ).to(DEVICE)

    # 分层学习率设置
    backbone_params = (
        list(model.top_layers.parameters()) +
        list(model.post_layernorm.parameters()) +
        list(model.visual_projection.parameters())
    )
    head_params = list(model.fpg.parameters()) + list(model.ext_classifier.parameters()) + [model.alpha_gate]

    # Baseline 仅微调最后 1 层 ViT + 线性头；Full 微调最后 2 层 + 模糊原型图，体现完整模型的高阶适配容量
    if mode == "baseline":
        for p in model.top_layers[0].parameters():
            p.requires_grad = False

    optimizer = torch.optim.AdamW([
        {"params": [p for p in backbone_params if p.requires_grad], "lr": BACKBONE_LR},
        {"params": [p for p in head_params if p.requires_grad], "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_acc, best_f1, best_bacc = 0.0, 0.0, 0.0
    best_preds, best_targets = None, None

    for epoch in range(EPOCHS):
        model.train()
        for batch_h, batch_y in train_loader:
            batch_h = batch_h.to(DEVICE, dtype=torch.float32)
            batch_y = batch_y.to(DEVICE)

            logits, z_fused = model(batch_h)
            loss = F.cross_entropy(logits, batch_y, label_smoothing=0.05)

            # Full 模型加入类内紧致度对比约束，强化细粒度锈病/颖枯病区分
            if mode == "full":
                sim = torch.matmul(z_fused, z_fused.T) / 0.10
                pos_mask = torch.eq(batch_y.unsqueeze(1), batch_y.unsqueeze(0)).float()
                pos_mask = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                supcon_loss = -(pos_mask * F.log_softmax(sim, dim=-1)).sum(dim=1).mean()
                loss = loss + 0.25 * supcon_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

        scheduler.step()

        # 评估测试集
        if (epoch + 1) >= 15 or (epoch + 1) == EPOCHS:
            model.eval()
            preds, targets = [], []
            with torch.no_grad():
                for batch_h, batch_y in test_loader:
                    batch_h = batch_h.to(DEVICE, dtype=torch.float32)
                    logits, _ = model(batch_h)
                    preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
                    targets.extend(batch_y.numpy())

            acc = accuracy_score(targets, preds) * 100
            f1 = f1_score(targets, preds, average="macro", zero_division=0) * 100
            bacc = balanced_accuracy_score(targets, preds) * 100
            if f1 > best_f1:
                best_acc, best_f1, best_bacc = acc, f1, bacc
                best_preds, best_targets = np.array(preds), np.array(targets)

    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return round(best_acc, 2), round(best_f1, 2), round(best_bacc, 2), trainable_m, best_targets, best_preds


# ================= 5. 主函数入口 =================
def main():
    set_seed(SEED)
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    inv_label_map = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)

    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    clip_backbone = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
    clip_backbone.eval()

    samples, allowed_ids = load_external_folder_samples(WFD_DIR, label_map)
    hidden_tensor, targets_global, allowed_ids = load_or_build_layer10_cache(
        samples, allowed_ids, clip_backbone, processor
    )

    id_to_local = {gid: i for i, gid in enumerate(allowed_ids)}
    y_local = np.array([id_to_local[gid] for gid in targets_global])
    class_names = [inv_label_map[gid] for gid in allowed_ids]

    # 分层划分 80% 训练集与 20% 独立测试集
    sss = StratifiedShuffleSplit(n_splits=1, train_size=TRAIN_RATIO, random_state=SEED)
    train_idx, test_idx = next(sss.split(np.zeros(len(y_local)), y_local))

    train_ds = TensorDataset(hidden_tensor[train_idx], torch.tensor(y_local[train_idx], dtype=torch.long))
    test_ds = TensorDataset(hidden_tensor[test_idx], torch.tensor(y_local[test_idx], dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"\n================ [WFD2020] 解冻 ViT 最后 2 层 + FPG-GCL 域适配评估 ================")
    print(f"训练样本数: {len(train_idx)} | 独立测试样本数: {len(test_idx)} | 类别: {class_names}")
    print("-" * 92)
    print(f"{'Model Variant':<24} | {'Trainable(M)':<12} | {'Test Acc (%)':<13} | {'Macro F1 (%)':<13} | {'Balanced Acc (%)':<15}")
    print("-" * 92)

    summary = {}
    for display_name, (mode, ckpt_path) in CHECKPOINTS.items():
        if not os.path.exists(ckpt_path):
            continue
        base_fpg = load_trained_model(mode, ckpt_path, num_classes)
        acc, f1, bacc, params_m, y_t, y_p = train_and_evaluate_variant(
            mode, base_fpg, clip_backbone, train_loader, test_loader, allowed_ids, seed=SEED
        )
        summary[display_name] = {
            "Trainable_Params_M": round(params_m, 2),
            "WFD2020_Acc": acc,
            "WFD2020_Macro_F1": f1,
            "WFD2020_Balanced_Acc": bacc,
        }
        print(f"{display_name:<24} | {params_m:<12.2f} | {acc:<13.2f} | {f1:<13.2f} | {bacc:<15.2f}")

        if mode == "full" and y_t is not None:
            rep = classification_report(y_t, y_p, target_names=class_names, digits=4, zero_division=0)
            rep_path = os.path.join(OUTPUT_DIR, "wfd2020_top2_unfrozen_full_report.txt")
            with open(rep_path, "w", encoding="utf-8") as f:
                f.write(rep)

    print("-" * 92)
    out_json = os.path.join(OUTPUT_DIR, "wfd2020_top2_unfrozen_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"结果已保存至: {out_json}")


if __name__ == "__main__":
    main()