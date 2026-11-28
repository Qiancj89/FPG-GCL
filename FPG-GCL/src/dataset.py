import json
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPProcessor


def clean_string(s: str) -> str:
    """清理字符串为统一小写且无多余空格与下划线"""
    s = s.strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(s.split())


def match_target_category(raw_name: str, valid_categories: list[str]) -> str:
    """自适应对齐标准类别名"""
    clean_name = clean_string(raw_name)

    if clean_name in valid_categories:
        return clean_name

    tokens = clean_name.split()
    if tokens and tokens[-1] in ["valid", "test", "train", "val"]:
        stripped_name = " ".join(tokens[:-1])
        if stripped_name in valid_categories:
            return stripped_name

    for cat in sorted(valid_categories, key=lambda x: len(x), reverse=True):
        if cat in clean_name or clean_name in cat:
            return cat

    return clean_name


class MultimodalWheatDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        processor: CLIPProcessor,
        label_map: dict = None,
        image_root: str = "./Dataset_v2/Kaggle"
    ):
        self.processor = processor
        self.image_root = Path(image_root)
        self.raw_samples = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.raw_samples.append(json.loads(line))

        if label_map is None:
            raw_cats = {clean_string(s["category"]) for s in self.raw_samples}
            base_cats = set()
            for c in raw_cats:
                tokens = c.split()
                if tokens and tokens[-1] in ["valid", "test", "train", "val"]:
                    base_cats.add(" ".join(tokens[:-1]))
                else:
                    base_cats.add(c)
            categories = sorted(list(base_cats))
            self.label_map = {cat: i for i, cat in enumerate(categories)}
        else:
            self.label_map = label_map

        valid_cat_list = list(self.label_map.keys())

        self.samples = []
        for item in self.raw_samples:
            matched_cat = match_target_category(item["category"], valid_cat_list)
            if matched_cat not in self.label_map:
                print(f"[警告] 无法识别类别: '{item['category']}'，已跳过该样本。")
                continue

            abs_path = Path(item.get("image_abs_path", ""))
            if not abs_path.exists() and "image_rel_path" in item:
                abs_path = self.image_root / item["image_rel_path"]

            if not abs_path.exists():
                print(f"[警告] 图像文件不存在: '{abs_path}'，已跳过该样本。")
                continue

            item["resolved_image_path"] = str(abs_path)
            item["category"] = matched_cat
            self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item["resolved_image_path"]).convert("RGB")
        text = item["description"]
        label = self.label_map[item["category"]]

        inputs = self.processor(
            text=[text],
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True
        )

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }