from pathlib import Path

LABELS_DIR = Path("data/invincible/labels")

class_names = {
    0: "Invincible",
    1: "Atom Eve",
    2: "Omni-Man",
}

class_counts = {
    0: 0,
    1: 0,
    2: 0,
}

label_files = list(LABELS_DIR.glob("*.txt"))

for label_file in label_files:
    with label_file.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            class_id = int(parts[0])

            if class_id not in class_counts:
                print(
                    f"WARNING: {label_file.name} "
                    f"contains unknown class {class_id}"
                )
                continue

            class_counts[class_id] += 1


print(f"Label files: {len(label_files)}")
print()

print("Objects per class:")

for class_id, name in class_names.items():
    print(f"{name}: {class_counts[class_id]}")

print()
print("Total objects:", sum(class_counts.values()))
