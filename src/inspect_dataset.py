from pathlib import Path

LABELS_DIR = Path("data/invincible/labels")

CLASS_NAMES = {
    0: "Invincible",
    1: "Atom Eve",
    2: "Omni-Man",
}

for label_file in sorted(LABELS_DIR.glob("*.txt")):
    classes = []

    with label_file.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            class_id = int(line.split()[0])
            classes.append(CLASS_NAMES[class_id])

    print(f"{label_file.stem}: {', '.join(classes)}")
