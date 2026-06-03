import argparse

import cv2

from .attendance import mark_attendance
from .config import (
    DEFAULT_CAMERA_INDEX,
    LABELS_FILE,
    MODEL_FILE,
    RECOGNITION_CONFIDENCE_THRESHOLD,
    ensure_directories,
)
from .utils import (
    create_face_detector,
    create_recognizer,
    crop_and_prepare_face,
    detect_faces,
    read_labels,
    read_students,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recognize faces and mark attendance.")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    parser.add_argument(
        "--threshold",
        type=float,
        default=RECOGNITION_CONFIDENCE_THRESHOLD,
        help="Maximum LBPH confidence distance accepted as a match.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()

    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        raise RuntimeError("Model files are missing. Run src.train_model first.")

    students = read_students()
    label_to_student = read_labels(LABELS_FILE)
    detector = create_face_detector()
    recognizer = create_recognizer()
    recognizer.read(str(MODEL_FILE))

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Unable to open webcam index {args.camera}")

    print("Starting recognition. Press q to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Unable to read from webcam.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray, detector)

            for face_box in faces:
                x, y, width, height = face_box
                prepared_face = crop_and_prepare_face(gray, face_box)
                label, confidence = recognizer.predict(prepared_face)
                student_id = label_to_student.get(label)

                if student_id is not None and confidence <= args.threshold:
                    name = students.get(student_id, f"Student {student_id}")
                    marked = mark_attendance(student_id, name)
                    status = "Marked" if marked else "Present"
                    text = f"{name} | {status} | {confidence:.1f}"
                    color = (0, 180, 0)
                else:
                    text = "Unknown"
                    color = (0, 0, 220)

                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(
                    frame,
                    text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )

            cv2.imshow("Face Recognition Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
