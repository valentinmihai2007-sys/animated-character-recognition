from pathlib import Path
import cv2

IMAGE_DIR = Path("data/invincible_908/train/images")
LABEL_DIR = Path("data/invincible_908/train/labels")

NAMES = {
    0: "Invincible",
    1: "Atom Eve",
    2: "Omni-Man",
}


def main():
    image_path = IMAGE_DIR / "003.png"
    label_path = LABEL_DIR / "003.txt"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    h, w = image.shape[:2]

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        cls, xc, yc, bw, bh = map(float, line.split())

        cls = int(cls)

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            3,
        )

        cv2.putText(
            image,
            NAMES[cls],
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2,
        )

    output = Path("runs/label_check_003.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output), image)

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()

