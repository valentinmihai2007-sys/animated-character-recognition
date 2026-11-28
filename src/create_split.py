from pathlib import Path
import shutil


SOURCE_IMAGES = Path("data/invincible_908/source/images")
SOURCE_LABELS = Path("data/invincible_908/source/labels")
OUTPUT_DIR = Path("data/invincible_908")


TRAIN = [
    "003", "005", "007", "008", "012", "013", "014",
    "016", "017", "019", "020", "022", "025", "027", "029",
    "032", "034", "036", "038", "040", "041", "043", "045",
    "046", "048", "050", "051",
    "054", "057", "058",
]

VAL = [
    "009", "015", "018", "026", "037", "042", "049",
]

TEST = [
    "010", "011", "023", "028", "033", "039", "044",
]


SPLITS = {
    "train": TRAIN,
    "val": VAL,
    "test": TEST,
}


def create_directories():
    for split in SPLITS:
        (OUTPUT_DIR / split / "images").mkdir(
            parents=True,
            exist_ok=True,
        )

        (OUTPUT_DIR / split / "labels").mkdir(
            parents=True,
            exist_ok=True,
        )


def copy_pair(image_id: str, split: str):
    image = SOURCE_IMAGES / f"{image_id}.png"
    label = SOURCE_LABELS / f"{image_id}.txt"

    if not image.exists():
        raise FileNotFoundError(f"Missing image: {image}")

    if not label.exists():
        raise FileNotFoundError(f"Missing label: {label}")

    shutil.copy2(
        image,
        OUTPUT_DIR / split / "images" / image.name,
    )

    shutil.copy2(
        label,
        OUTPUT_DIR / split / "labels" / label.name,
    )


create_directories()

for split, image_ids in SPLITS.items():
    for image_id in image_ids:
        copy_pair(image_id, split)

print("Dataset split created successfully!")

for split, image_ids in SPLITS.items():
    print(f"{split}: {len(image_ids)} images")
