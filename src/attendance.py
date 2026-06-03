import csv
from datetime import datetime

from .config import ATTENDANCE_DIR, ensure_directories


def today_attendance_file():
    ensure_directories()
    return ATTENDANCE_DIR / f"{datetime.now():%Y-%m-%d}.csv"


def load_marked_students() -> set[int]:
    attendance_file = today_attendance_file()
    if not attendance_file.exists():
        return set()

    with attendance_file.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return {
            int(row["student_id"])
            for row in reader
            if row.get("student_id")
        }


def mark_attendance(student_id: int, name: str) -> bool:
    attendance_file = today_attendance_file()
    already_marked = load_marked_students()
    if student_id in already_marked:
        return False

    is_new_file = not attendance_file.exists()
    timestamp = datetime.now()

    with attendance_file.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_file:
            writer.writerow(["student_id", "name", "date", "time"])
        writer.writerow(
            [
                student_id,
                name,
                timestamp.strftime("%Y-%m-%d"),
                timestamp.strftime("%H:%M:%S"),
            ]
        )

    return True
