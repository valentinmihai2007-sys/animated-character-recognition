from pathlib import Path


CLASS_NAMES = {
    0: "Invincible",
    1: "Atom Eve",
    2: "Omni-Man",
}


for split in ["train", "val", "test"]:
    images_dir = Path(f"data/invincible/{split}/images")
    labels_dir = Path(f"data/invincible/{split}/labels")

    images = {
        image.stem
        for image in images_dir.iterdir()
        if image.is_file()
    }

    labels = {
        label.stem
        for label in labels_dir.glob("*.txt")
    }

    print(f"\n--- {split.upper()} ---")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")

    missing_labels = images - labels
    missing_images = labels - images

    print(f"Images without labels: {len(missing_labels)}")
    print(f"Labels without images: {len(missing_images)}")

    class_counts = {0: 0, 1: 0, 2: 0}

    for label_file in labels_dir.glob("*.txt"):
        with label_file.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()

                if not line:
                    continue

                class_id = int(line.split()[0])
                class_counts[class_id] += 1

    for class_id, name in CLASS_NAMES.items():
        print(f"{name}: {class_counts[class_id]}")