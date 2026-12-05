
from pathlib import Path

root = Path("DME_OCT_images")

# Locate the DME folder
if (root / "DME").exists():
    root = root / "DME"

print("Dataset location:", root.resolve())

total = 0

for split in ["train", "test", "val"]:
    folder = root / split

    if not folder.exists():
        print(split, "folder NOT FOUND")
        continue

    images = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in [".jpeg", ".jpg"]
    ]

    print(f"{split}: {len(images)} images")
    total += len(images)

    if images:
        print("Sample image:", images[0].name)

print("\nTOTAL IMAGES:", total)
