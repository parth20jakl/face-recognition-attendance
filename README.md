# Face Recognition Attendance System

A Python and OpenCV-based attendance system that detects faces through a webcam, trains a face recognition model from captured images, and records attendance automatically in daily CSV files.

## Features

- Capture face samples from a webcam for each student.
- Train an LBPH face recognition model.
- Detect and recognize faces in real time.
- Mark each recognized student once per day.
- Store attendance records as CSV files.

## Project Structure

```text
.
├── attendance/              # Generated daily attendance CSV files
├── data/
│   ├── faces/               # Captured training images
│   ├── models/              # Trained recognizer model
│   └── students.csv         # Student registry
├── src/
│   ├── attendance.py        # Attendance CSV helpers
│   ├── capture_faces.py     # Webcam dataset capture command
│   ├── config.py            # Shared paths and settings
│   ├── recognize.py         # Real-time recognition and attendance command
│   ├── train_model.py       # Model training command
│   └── utils.py             # Shared OpenCV helpers
└── requirements.txt
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Usage

### 1. Capture Face Images

Run this once for each student:

```powershell
python -m src.capture_faces --student-id 101 --name "Aarav Sharma"
```

Look at the webcam while the app collects samples. Press `q` to stop early.

### 2. Train the Recognition Model

```powershell
python -m src.train_model
```

### 3. Start Attendance Recognition

```powershell
python -m src.recognize
```

When a trained face is recognized confidently, the system records attendance in:

```text
attendance/YYYY-MM-DD.csv
```

Press `q` to close the webcam window.

## Notes

- The recognizer uses OpenCV LBPH, so `opencv-contrib-python` is required.
- Good lighting and front-facing samples improve accuracy.
- Capture at least 40-60 images per student for better results.
