import os
import shutil
from pathlib import Path

BASE = Path(".")

# Maps PlantDoc folder name -> your original class folder name
MAPPING = {
    "Apple_leaf": "Apple___healthy",
    "Apple_rust_leaf": "Apple___Cedar_apple_rust",
    "Apple_Scab_Leaf": "Apple___Apple_scab",
    "Bell_pepper_leaf": "Pepper,_bell___healthy",
    "Bell_pepper_leaf_spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry_leaf": "Blueberry___healthy",
    "Cherry_leaf": "Cherry_(including_sour)___healthy",
    "Corn_Gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_rust_leaf": "Corn_(maize)___Common_rust_",
    "grape_leaf": "Grape___healthy",
    "grape_leaf_black_rot": "Grape___Black_rot",
    "Peach_leaf": "Peach___healthy",
    "Potato_leaf_early_blight": "Potato___Early_blight",
    "Potato_leaf_late_blight": "Potato___Late_blight",
    "Raspberry_leaf": "Raspberry___healthy",
    "Soyabean_leaf": "Soybean___healthy",
    "Squash_Powdery_mildew_leaf": "Squash___Powdery_mildew",
    "Strawberry_leaf": "Strawberry___healthy",
    "Tomato_Early_blight_leaf": "Tomato___Early_blight",
    "Tomato_leaf": "Tomato___healthy",
    "Tomato_leaf_bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato_leaf_late_blight": "Tomato___Late_blight",
    "Tomato_leaf_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato_leaf_yellow_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mold_leaf": "Tomato___Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_two_spotted_spider_mites_leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}

def merge_folder(source_root, dest_root, prefix):
    """Move all images from PlantDoc-named folders into matching dest folders."""
    total_moved = 0
    for plantdoc_name, original_name in MAPPING.items():
        src_dir = source_root / plantdoc_name
        dst_dir = dest_root / original_name

        if not src_dir.exists():
            continue
        if not dst_dir.exists():
            print(f"  WARNING: destination {dst_dir} doesn't exist, skipping {plantdoc_name}")
            continue

        images = list(src_dir.glob("*"))
        for img_path in images:
            if img_path.is_file():
                new_name = f"{prefix}_{img_path.name}"
                dst_path = dst_dir / new_name
                shutil.move(str(img_path), str(dst_path))
                total_moved += 1

        # Remove now-empty PlantDoc source folder
        try:
            src_dir.rmdir()
        except OSError:
            pass  # not empty (unexpected file types left behind), leave it

        print(f"  {plantdoc_name} -> {original_name}: moved {len(images)} images")

    return total_moved

print("=== Merging PlantDoc train images into train/ ===")
train_moved = merge_folder(BASE / "train", BASE / "train", "plantdoc")

print("\n=== Merging PlantDoc test images into valid/ ===")
valid_moved = merge_folder(BASE / "test", BASE / "valid", "plantdoc")

print(f"\nDone. Moved {train_moved} images into train/, {valid_moved} images into valid/")