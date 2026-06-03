import csv
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .config import IMAGE_SIZE, STUDENTS_FILE, ensure_directories


def create_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Unable to load Haar cascade from {cascade_path}")
    return detector


def create_recognizer():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError(
            "OpenCV LBPH recognizer is unavailable. Install opencv-contrib-python."
        )
    return cv2.face.LBPHFaceRecognizer_create()


def detect_faces(gray_frame: np.ndarray, detector: cv2.CascadeClassifier):
    return detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(70, 70),
    )


def crop_and_prepare_face(gray_frame: np.ndarray, face_box) -> np.ndarray:
    x, y, width, height = face_box
    face = gray_frame[y : y + height, x : x + width]
    return cv2.resize(face, IMAGE_SIZE)


def normalize_name(name: str) -> str:
    return " ".join(name.strip().split())


def upsert_student(student_id: int, name: str) -> None:
    ensure_directories()
    name = normalize_name(name)
    students = read_students()
    students[student_id] = name

    with STUDENTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["student_id", "name"])
        for saved_id in sorted(students):
            writer.writerow([saved_id, students[saved_id]])


def read_students() -> dict[int, str]:
    if not STUDENTS_FILE.exists():
        return {}

    with STUDENTS_FILE.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return {
            int(row["student_id"]): row["name"]
            for row in reader
            if row.get("student_id") and row.get("name")
        }


def read_labels(labels_file: Path) -> dict[int, int]:
    with labels_file.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return {
            int(row["label"]): int(row["student_id"])
            for row in reader
            if row.get("label") and row.get("student_id")
        }


def write_labels(labels_file: Path, label_rows: Iterable[tuple[int, int]]) -> None:
    with labels_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "student_id"])
        writer.writerows(label_rows)
