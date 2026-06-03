import cv2
import numpy as np

from .config import FACES_DIR, LABELS_FILE, MODEL_FILE, ensure_directories
from .utils import create_recognizer, write_labels


def main() -> None:
    ensure_directories()
    recognizer = create_recognizer()

    faces: list[np.ndarray] = []
    labels: list[int] = []
    label_rows: list[tuple[int, int]] = []

    student_dirs = sorted(
        [path for path in FACES_DIR.iterdir() if path.is_dir()],
        key=lambda path: int(path.name) if path.name.isdigit() else path.name,
    )

    for label, student_dir in enumerate(student_dirs):
        if not student_dir.name.isdigit():
            continue

        student_id = int(student_dir.name)
        label_rows.append((label, student_id))

        for image_path in sorted(student_dir.glob("*.jpg")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(image)
            labels.append(label)

    if not faces:
        raise RuntimeError("No training images found. Run src.capture_faces first.")

    recognizer.train(faces, np.array(labels))
    recognizer.save(str(MODEL_FILE))
    write_labels(LABELS_FILE, label_rows)

    print(f"Trained model with {len(faces)} images from {len(label_rows)} students.")
    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
