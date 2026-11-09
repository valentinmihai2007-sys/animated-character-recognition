from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

images_dir = Path("data/invincible/images")
labels_dir = Path("data/invincible/labels")

images = {
    image.stem
    for image in images_dir.iterdir()
    if image.suffix.lower() in IMAGE_EXTENSIONS
}

labels = {
    label.stem
    for label in labels_dir.glob("*.txt")
}

images_without_labels = images - labels
labels_without_images = labels - images

print(f"Images: {len(images)}")
print(f"Labels: {len(labels)}")

print(f"\nImages without labels: {len(images_without_labels)}")
for name in sorted(images_without_labels):
    print(f"  {name}")

print(f"\nLabels without images: {len(labels_without_images)}")
for name in sorted(labels_without_images):
    print(f"  {name}")

if not images_without_labels and not labels_without_images:
    print("\nAll images have corresponding labels and vice versa.")
else:
    print("\nThere are mismatches between images and labels.")
