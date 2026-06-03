import argparse

import cv2

from .config import DEFAULT_CAMERA_INDEX, DEFAULT_SAMPLE_COUNT, FACES_DIR, ensure_directories
from .utils import (
    create_face_detector,
    crop_and_prepare_face,
    detect_faces,
    normalize_name,
    upsert_student,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture face samples for a student.")
    parser.add_argument("--student-id", type=int, required=True, help="Numeric student ID.")
    parser.add_argument("--name", required=True, help="Student full name.")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()

    student_name = normalize_name(args.name)
    student_dir = FACES_DIR / str(args.student_id)
    student_dir.mkdir(parents=True, exist_ok=True)
    upsert_student(args.student_id, student_name)

    detector = create_face_detector()
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Unable to open webcam index {args.camera}")

    captured = len(list(student_dir.glob("*.jpg")))
    target = captured + args.samples

    print(f"Capturing {args.samples} samples for {student_name} ({args.student_id}).")
    print("Press q to stop early.")

    try:
        while captured < target:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Unable to read from webcam.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray, detector)

            for face_box in faces:
                x, y, width, height = face_box
                prepared_face = crop_and_prepare_face(gray, face_box)
                captured += 1
                image_path = student_dir / f"{args.student_id}_{captured:04d}.jpg"
                cv2.imwrite(str(image_path), prepared_face)

                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 180, 0), 2)
                cv2.putText(
                    frame,
                    f"Samples: {captured}/{target}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 0),
                    2,
                )
                break

            cv2.imshow("Capture Face Samples", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {captured} total samples in {student_dir}")


if __name__ == "__main__":
    main()
