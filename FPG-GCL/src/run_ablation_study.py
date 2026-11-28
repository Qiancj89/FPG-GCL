import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm

from dataset import MultimodalWheatDataset
from model_fpg_gcl import FuzzyPrototypeLayer, FuzzyPrototypeGraphReasoning, SoftFuzzyContrastiveLoss

# ================= 训练超参数（严格对齐 train_full_fpg_gcl_fixed.py） =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
LR = 2e-4
WEIGHT_DECAY = 1e-3
EPOCHS = 100
SEED = 42

IMAGE_ROOT = "./Dataset_v2/Kaggle"
JSONL_DIR = "./Dataset_v2/Kaggle_multimodal_pairs_en"
CLIP_ID = "openai/clip-vit-base-patch32"
OUTPUT_DIR = "./ablation_results_aligned"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AblationFPGNetwork(nn.Module):
    """
    与新版 FPG_GCL_Network 严格对齐的消融变体架构：
    - baseline: 仅视觉/文本投影 + 分类头（无模糊原型、无图推理）
    - no_graph: 保留模糊原型投影与隶属度加权读出，移除原型间图消息传递
    - no_fuzzy: 保留原型银行与静态原型图消息传递，移除图像模糊隶属度动态门控
    """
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

        if self.mode in ["no_graph", "no_fuzzy"]:
            self.fuzzy_layer = FuzzyPrototypeLayer(feat_dim=proj_dim, num_prototypes=num_prototypes)

        if self.mode == "no_graph":
            self.readout_proj = nn.Sequential(
                nn.Linear(proj_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(proj_dim, proj_dim)
            )
            self.out_norm = nn.LayerNorm(proj_dim)
            self.res_scale = nn.Parameter(torch.tensor(0.25))
        elif self.mode == "no_fuzzy":
            self.graph_reasoning = FuzzyPrototypeGraphReasoning(feat_dim=proj_dim, num_prototypes=num_prototypes)

        self.criterion_contrastive = SoftFuzzyContrastiveLoss(temperature=0.07)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, num_classes)
        )

    def encode_branch(self, feat: torch.Tensor, proj_layer: nn.Module):
        z = proj_layer(feat)
        if self.mode == "baseline":
            z_out = F.normalize(z, p=2, dim=-1)
            mu = z_out
            return z_out, mu

        z_norm, mu, log_mu = self.fuzzy_layer(z)
        if self.mode == "no_graph":
            # 仅按隶属度读取原型加权平均，不经过原型间图消息传递
            proto_norm = F.normalize(self.fuzzy_layer.prototypes, p=2, dim=-1)
            pooled = torch.matmul(mu, proto_norm)
            z_out = self.out_norm(z_norm + self.res_scale * self.readout_proj(pooled))
            return z_out, mu

        if self.mode == "no_fuzzy":
            # 移除图像模糊门控，使用均匀先验驱动静态原型图
            uniform_log_mu = torch.zeros_like(log_mu)
            z_out = self.graph_reasoning(z_norm, self.fuzzy_layer.prototypes, mu, uniform_log_mu)
            return z_out, mu

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor = None, labels: torch.Tensor = None):
        z_i_out, mu_i = self.encode_branch(img_feat, self.img_proj)
        logits = self.classifier(z_i_out)

        if txt_feat is not None and labels is not None:
            z_t_out, mu_t = self.encode_branch(txt_feat, self.txt_proj)
            cls_loss = F.cross_entropy(logits, labels)
            contrastive_loss = self.criterion_contrastive(z_i_out, z_t_out, mu_i, mu_t, labels=labels)
            return logits, cls_loss, contrastive_loss

        return logits, z_i_out


def train_variant(variant_key, display_name, train_loader, valid_loader, clip_backbone, num_classes, label_map):
    print(f"\n" + "=" * 65)
    print(f" 正在训练消融变体: {display_name} ({EPOCHS} Epochs)")
    print("=" * 65)

    set_seed(SEED)
    save_path = os.path.join(OUTPUT_DIR, f"best_{variant_key}.pth")

    model = AblationFPGNetwork(
        mode=variant_key,
        visual_in_dim=512,
        text_in_dim=512,
        proj_dim=256,
        num_classes=num_classes,
        num_prototypes=num_classes * 2,
        dropout_rate=0.3
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        alpha = max(0.2, 0.5 - 0.3 * (epoch / EPOCHS))

        pbar = tqdm(train_loader, desc=f"[{variant_key}] Epoch {epoch+1:02d}/{EPOCHS}")
        for batch in pbar:
            pixel_values = batch["pixel_values"].to(DEVICE)
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            with torch.no_grad():
                img_feat = clip_backbone.get_image_features(pixel_values=pixel_values)
                txt_feat = clip_backbone.get_text_features(input_ids=input_ids, attention_mask=attn_mask)

            optimizer.zero_grad()
            logits, cls_loss, contrastive_loss = model(img_feat, txt_feat, labels=labels)

            loss = cls_loss + alpha * contrastive_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=-1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{total_correct/total_samples:.4f}"})

        scheduler.step()
        train_acc = total_correct / total_samples

        model.eval()
        val_correct, val_samples = 0, 0
        with torch.no_grad():
            for batch in valid_loader:
                pixel_values = batch["pixel_values"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                img_feat = clip_backbone.get_image_features(pixel_values=pixel_values)
                logits, _ = model(img_feat)
                preds = torch.argmax(logits, dim=-1)
                val_correct += (preds == labels).sum().item()
                val_samples += labels.size(0)

        val_acc = val_correct / val_samples
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": best_val_acc,
                "label_map": label_map
            }, save_path)

        flag = " [*BEST*]" if is_best else ""
        print(f"Epoch {epoch+1:02d}: Train Loss={total_loss/total_samples:.4f}, Train Acc={train_acc:.4f} | Valid Acc={val_acc:.4f} (Best={best_val_acc:.4f}){flag}")

    print(f"\n[完成] 变体 [{display_name}] 最高验证准确率: {best_val_acc*100:.2f}%，权重存入: {save_path}\n")
    return best_val_acc


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    clip_backbone = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
    for param in clip_backbone.parameters():
        param.requires_grad = False
    clip_backbone.eval()

    train_set = MultimodalWheatDataset(os.path.join(JSONL_DIR, "train_pairs.jsonl"), processor, image_root=IMAGE_ROOT)
    valid_set = MultimodalWheatDataset(os.path.join(JSONL_DIR, "valid_pairs.jsonl"), processor, label_map=train_set.label_map, image_root=IMAGE_ROOT)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)
    num_classes = len(train_set.label_map)

    ablation_targets = [
        ("baseline", "Baseline (CLIP Linear)"),
        ("no_fuzzy", "w/o Fuzzy Gating"),
        ("no_graph", "w/o Graph Reasoning"),
    ]

    ablation_val_scores = {}
    for key, display_name in ablation_targets:
        ablation_val_scores[display_name] = train_variant(
            key, display_name, train_loader, valid_loader, clip_backbone, num_classes, train_set.label_map
        )

    with open(os.path.join(OUTPUT_DIR, "ablation_validation_accs.json"), "w", encoding="utf-8") as f:
        json.dump(ablation_val_scores, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()