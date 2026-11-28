import os
import json
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)
from qwen_vl_utils import process_vision_info

# ================= 基础配置 =================
DATASET_ROOT = "./Dataset_v2/Kaggle"
SPLITS = ["train", "valid", "test"]
OUTPUT_DIR = "./Dataset_v2/Kaggle_multimodal_pairs_en"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
BATCH_CHECKPOINT_STEP = 50

STRUCTURED_PROMPT_EN = """You are an expert in plant pathology and agricultural computer vision. Examine this wheat leaf image carefully and provide a rigorous, concise morphological description of the disease manifestations (strictly 60-100 words in total).
Your description must systematically cover:
1. Lesion Density: The spatial density, coverage fraction, and whether lesions are discrete or coalesced.
2. Color Transition: The gradient from lesion center to margins (e.g., bright yellow to brownish necrosis with chlorotic halos).
3. Vein Pattern: Whether lesions run strictly parallel to the longitudinal leaf veins forming stripe-like streaks or breach the veins.
4. Micro-pustule Features: Evidence of uredinia pustules, raised powdery textures, epidermal rupture, or sporulation.

Output ONLY the continuous factual description paragraph. Do NOT add greetings, bullet numbering, or introductory labels."""


def load_vlm_model_quantized(model_id: str):
    """配置 4-bit NF4 量化以适应单卡显存"""
    print(f"Loading 4-bit quantized model: {model_id}...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        device_map="auto"
    )

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28
    )
    return model, processor


def generate_description(model, processor, image_path: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": STRUCTURED_PROMPT_EN},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    return output_text


def process_split(split_name: str, model, processor):
    split_dir = Path(DATASET_ROOT) / split_name
    if not split_dir.exists():
        print(f"Directory not found: {split_dir}, skipping.")
        return

    output_file = Path(OUTPUT_DIR) / f"{split_name}_pairs.jsonl"

    processed_images = set()
    if output_file.exists():
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    processed_images.add(item["image_rel_path"])
        print(f"[{split_name}] Found checkpoint: skipping {len(processed_images)} processed images.")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".webp"}
    image_paths = sorted([p for p in split_dir.rglob("*") if p.suffix.lower() in valid_exts])
    print(f"[{split_name}] Total images: {len(image_paths)}, Remaining: {len(image_paths) - len(processed_images)}")

    buffer = []
    with open(output_file, "a", encoding="utf-8") as f_out:
        for p in tqdm(image_paths, desc=f"Processing {split_name}"):
            rel_path = str(p.relative_to(DATASET_ROOT)).replace("\\", "/")
            if rel_path in processed_images:
                continue

            try:
                with Image.open(p) as img:
                    img.verify()

                desc = generate_description(model, processor, str(p))
                category_label = p.parent.name

                record = {
                    "image_rel_path": rel_path,
                    "image_abs_path": str(p.resolve()).replace("\\", "/"),
                    "category": category_label,
                    "description": desc
                }
                buffer.append(record)

                if len(buffer) >= BATCH_CHECKPOINT_STEP:
                    for b in buffer:
                        f_out.write(json.dumps(b, ensure_ascii=False) + "\n")
                    f_out.flush()
                    buffer.clear()

            except Exception as e:
                print(f"\nError processing [{p}]: {e}")
                continue

        if buffer:
            for b in buffer:
                f_out.write(json.dumps(b, ensure_ascii=False) + "\n")
            f_out.flush()
            buffer.clear()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model, processor = load_vlm_model_quantized(MODEL_ID)

    for split in SPLITS:
        print(f"\n================ Processing Split: {split} ================")
        process_split(split, model, processor)

    print(f"\nMultimodal image-text dataset successfully saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()