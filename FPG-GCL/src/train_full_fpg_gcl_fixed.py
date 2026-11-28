import os
import json
import random
import numpy as np
import torch
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm

from dataset import MultimodalWheatDataset
from model_fpg_gcl import FPG_GCL_Network

# ================= 训练超参数 =================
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
SAVE_PATH = os.path.join(OUTPUT_DIR, "best_full.pth")
LABEL_MAP_PATH = "label_map.json"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"使用计算设备: {DEVICE}")

    # 1. 载入并冻结 CLIP 骨干
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    clip_backbone = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
    for param in clip_backbone.parameters():
        param.requires_grad = False
    clip_backbone.eval()

    # 2. 载入 Dataset_v2/Kaggle 数据集
    print("正在载入数据集...")
    train_set = MultimodalWheatDataset(
        os.path.join(JSONL_DIR, "train_pairs.jsonl"),
        processor,
        image_root=IMAGE_ROOT
    )
    valid_set = MultimodalWheatDataset(
        os.path.join(JSONL_DIR, "valid_pairs.jsonl"),
        processor,
        label_map=train_set.label_map,
        image_root=IMAGE_ROOT
    )

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(train_set.label_map, f, ensure_ascii=False, indent=2)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(train_set.label_map)
    print(f"训练集样本: {len(train_set)}, 验证集样本: {len(valid_set)}, 类别数: {num_classes}")

    # 3. 实例化修复后的 FPG_GCL_Network
    model = FPG_GCL_Network(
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

    print("\n" + "=" * 65)
    print(f" 训练 Full FPG-GCL (原型图门控修复版, {EPOCHS} Epochs)")
    print("=" * 65)

    for epoch in range(EPOCHS):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        alpha = max(0.2, 0.5 - 0.3 * (epoch / EPOCHS))

        pbar = tqdm(train_loader, desc=f"[Full] Epoch {epoch+1:02d}/{EPOCHS}")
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

        # 验证集纯视觉推理评估（与测试阶段保持完全一致）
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
                "label_map": train_set.label_map
            }, SAVE_PATH)

        flag = " [*BEST SAVED*]" if is_best else ""
        print(f"Epoch {epoch+1:02d}: Train Loss={total_loss/total_samples:.4f}, Train Acc={train_acc:.4f} | Valid Acc={val_acc:.4f} (Peak={best_val_acc:.4f}){flag}")

    print(f"\n[训练完成] 修复版 Full 模型权重已保存至: {SAVE_PATH} (最佳 Valid Acc: {best_val_acc*100:.2f}%)")


if __name__ == "__main__":
    main()