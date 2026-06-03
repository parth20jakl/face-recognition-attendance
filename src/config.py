from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
MODELS_DIR = DATA_DIR / "models"
ATTENDANCE_DIR = ROOT_DIR / "attendance"

STUDENTS_FILE = DATA_DIR / "students.csv"
MODEL_FILE = MODELS_DIR / "lbph_face_model.yml"
LABELS_FILE = MODELS_DIR / "labels.csv"

IMAGE_SIZE = (200, 200)
DEFAULT_CAMERA_INDEX = 0
DEFAULT_SAMPLE_COUNT = 60
RECOGNITION_CONFIDENCE_THRESHOLD = 70.0


def ensure_directories() -> None:
    """Create runtime directories used by the application."""
    for path in (DATA_DIR, FACES_DIR, MODELS_DIR, ATTENDANCE_DIR):
        path.mkdir(parents=True, exist_ok=True)
