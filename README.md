# RoadGuard AI

**Tagline:** *Detect. Report. Repair.*

An AI-powered **Road Damage Detection and Reporting System** built with **Flask**, **Ultralytics YOLOv8**, **SQLAlchemy / SQLite**, **OpenCV**, **Leaflet / Folium / OpenStreetMap**, **Chart.js**, and **ReportLab**.

---

## Live Links

- **GitHub Pages UI:** https://senku72.github.io/RoadGuard-AI/
- **All-Python Streamlit App:** https://roadguard-ai-senku72.streamlit.app/

---

## Internship & Academic Details

- **Student Name:** Gangadiya Sumit Mukeshbhai
- **Enrollment No.:** `2401031000020`
- **Institute:** Silver Oak College of Engineering & Technology (Silver Oak University)
- **Branch & Semester:** B.Tech (IT) — 6th Semester
- **Training Program:** CSRBOX – IBM SkillsBuild (Ahmedabad, Gujarat)
- **Domain:** Machine Learning, Deep Learning, Computer Vision & Smart City Infrastructure

---

## Key Features

- **Dual Theme Interface (Dark Mode & Light Mode)**: Persistent theme switcher in the navbar/topbar (`localStorage`), adapting glassmorphism cards, tables, Leaflet popups, and Chart.js visualizations.
- **Landing Page (`/`)**: Modern Smart City UI with live SQLite & AI model status summary.
- **AI Damage Detection (`/detection`)**: Drag-and-drop JPG/JPEG/PNG upload, live preview, YOLOv8s RDD2022 inference (`models/best.pt`), side-by-side original vs. annotated image comparison, bounding box table, confidence percentages, processing latency, and annotated image download. Rejects generic COCO weights and never fabricates predictions.
- **Explainable Damage Assessment (`/assessment`)**: Computes transparent heuristic severity (`LOW`, `MEDIUM`, `HIGH`), repair priority, and suggested maintenance action without falsely claiming physical depth measurements or certified safety compliance.
- **Submit Damage Report (`/submit-report`)**: CSRF-protected submission form with optional Leaflet map pin picker, attached AI detections, unique `RG-YYYYMMDD-XXXXXX` tracking IDs, and SQLite persistence.
- **Admin Dashboard (`/dashboard`)**: Live SQLite KPI cards and five interactive Chart.js visualizations (category distribution, severity split, report status, monthly reports, and damage trends) with search, date, and severity filters.
- **Interactive Damage Map (`/map`)**: Leaflet + OpenStreetMap view defaulted to **Ahmedabad, Gujarat, India** (`23.0225, 72.5714`), plotting only reports with verified GPS coordinates using Green (`LOW`), Orange (`MEDIUM`), and Red (`HIGH`) markers, plus manual coordinate lookup and standalone **Folium** HTML export.
- **Report Management (`/reports`, `/reports/<report_id>`)**: Search by Report ID or road name, filter by severity/status, transition workflow status (`Pending`, `In Progress`, `Resolved`), and record timestamped administrative remarks.
- **PDF Report Generation (`/reports/<report_id>/pdf`)**: ReportLab generator producing branded multi-section assessment briefs embedding road photographs, bounding boxes, and maintenance recommendations.

---

## Supported RDD2022 Classes

| Class ID | Code | Damage Type |
| :---: | :---: | :--- |
| `0` | `D00` | Longitudinal Crack |
| `1` | `D10` | Transverse Crack |
| `2` | `D20` | Alligator Crack |
| `3` | `D40` | Pothole |

---

## Included Dataset & Project Report Deliverables

- **YOLO Splits**: `dataset/train/` (`22` images, `100` bounding boxes) and `dataset/val/` (`6` images, `25` bounding boxes) with `dataset/dataset.yaml` and `dataset/dataset_summary.json`.
- **Tabular Dataset Exports**:
  - `dataset/roadguard_rdd2022_dataset.csv`
  - `dataset/roadguard_rdd2022_dataset.json`
  - `dataset/roadguard_rdd2022_dataset.xlsx`
- **Trained Model Weights**: `models/best.pt` (YOLOv8s fine-tuned on RDD2022 across `D00`, `D10`, `D20`, `D40`).
- **Project Report PDF**: `RoadGuard_AI_Project_Report.pdf` (overview, architecture, dataset summary, and UI/output screenshots).

---

## Project Structure

```text
RoadGuard-AI/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── RoadGuard_AI_Project_Report.pdf
├── .env.example
├── .gitignore
├── routes/
│   ├── main_routes.py
│   ├── detection_routes.py
│   ├── report_routes.py
│   ├── admin_routes.py
│   └── map_routes.py
├── modules/
│   ├── database.py
│   ├── detection.py
│   ├── severity.py
│   ├── image_processing.py
│   ├── report_generator.py
│   └── helpers.py
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── detection.html
│   ├── assessment.html
│   ├── dashboard.html
│   ├── submit_report.html
│   ├── map.html
│   ├── reports.html
│   ├── report_details.html
│   └── error.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── images/
│   └── uploads/
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_model.py
│   ├── fetch_rdd2022_sample.py
│   └── generate_project_report.py
├── tests/
│   └── test_roadguard.py
├── models/
│   └── best.pt
├── dataset/
│   ├── roadguard_rdd2022_dataset.csv
│   ├── roadguard_rdd2022_dataset.json
│   ├── roadguard_rdd2022_dataset.xlsx
│   ├── dataset.yaml
│   ├── dataset_summary.json
│   ├── train/
│   └── val/
├── generated_reports/
└── instance/
    └── roadguard.db
```

---

## VS Code Setup & Running Instructions

1. Open the `RoadGuard-AI/` folder in **Visual Studio Code**.
2. Select `.venv\Scripts\python.exe` (Python 3.11) via `Ctrl + Shift + P` -> **Python: Select Interpreter**.
3. If creating a fresh environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` if you want custom settings, then launch:
   ```powershell
   python app.py
   ```
5. Open `http://127.0.0.1:5000` in your browser.
6. Run the automated test suite anytime:
   ```powershell
   pytest -v
   ```

---

## Rebuilding Dataset or Retraining on Full RDD2022

1. Download official RDD2022 archives from https://github.com/sekilab/RoadDamageDetector into `dataset/raw/`, or fetch a balanced sample via:
   ```powershell
   python scripts/fetch_rdd2022_sample.py
   ```
2. Convert Pascal VOC XML annotations to YOLO format:
   ```powershell
   python scripts/prepare_dataset.py --raw-dir dataset/raw --output-dir dataset --val-split 0.2
   ```
3. Fine-tune YOLOv8:
   ```powershell
   python scripts/train_model.py --data dataset/dataset.yaml --weights yolov8n.pt --epochs 50 --batch 16 --imgsz 640 --device auto
   ```
