from pathlib import Path
from PIL import Image


def convert_images_to_real_png(folder_path: Path):
    for img_path in folder_path.rglob("*"):
        if img_path.is_file() and img_path.suffix.lower() in [
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
        ]:
            try:
                # Deschide imaginea indiferent de header-ul ei real
                with Image.open(img_path) as img:
                    # Daca este RGBA/P, o convertim la RGB pentru compatibilitate YOLO
                    if img.mode in ("RGBA", "P"):
                        img = img.convert("RGB")

                    # Salveaza din nou ca PNG valid
                    new_path = img_path.with_suffix(".png")
                    img.save(new_path, "PNG")

            except Exception as e:
                print(f"Fișier corupt sau necitibil: {img_path} - Eroare: {e}")


# Ruleaza conversia pe directoarele tale
dataset_dir = Path("data/invincible")
convert_images_to_real_png(dataset_dir)
print("Conversie finalizată cu succes!")