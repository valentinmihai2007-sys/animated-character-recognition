from pathlib import Path
import cv2

images_dir = Path("data/invincible/images")

failed = []

for image_path in sorted(images_dir.glob("*.png")):
    image = cv2.imread(str(image_path))

    if image is None:
        failed.append(image_path.name)

print(f"Total images: {len(list(images_dir.glob('*.png')))}")
print(f"Images OpenCV can read: {len(list(images_dir.glob('*.png'))) - len(failed)}")
print(f"Images OpenCV cannot read: {len(failed)}")

if failed:
    print("\nUnreadable images:")
    for name in failed:
        print(f"  {name}")
else:
    print("\nAll images can be read by OpenCV!")