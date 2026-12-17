import csv
from pathlib import Path
import torch
from PIL import Image
from transformers import pipeline

IMAGE_DIR = Path("sample_images")
OUT_CSV = Path("vision_results.csv")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

device = 0 if torch.cuda.is_available() else -1
classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224",
    device=device,
)

rows = []
for path in sorted(IMAGE_DIR.iterdir()):
    if path.suffix.lower() not in EXTS:
        continue
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            if img.width < 64 or img.height < 64:
                rows.append([path.name, "flagged_too_small", "", ""])
                continue
            top = classifier(img)[0]
            if top["score"] < 0.50:
                status = "needs_review"
            else:
                status = "ok"
            rows.append([path.name, status, top["label"], round(top["score"], 4)])
    except Exception:
        rows.append([path.name, "flagged_corrupt", "", ""])

with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "status", "top_label", "confidence"])
    writer.writerows(rows)

ok_count = sum(1 for r in rows if r[1] == "ok")
print(f"Checked {len(rows)} images: {ok_count} ok, {len(rows) - ok_count} flagged -> {OUT_CSV}")