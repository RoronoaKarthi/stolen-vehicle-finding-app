# Stolen Vehicle Detection System

An AI-powered application that leverages **YOLOv8** for vehicle/license plate detection and **Google Gemini 1.5 Flash** for high-accuracy license plate OCR. It scans uploaded images, video files, or a live webcam feed to identify license plates and alerts security operators when a plate matches the database of registered stolen vehicles.

---

## Features

- **Object Detection (YOLOv8)**: Detects plates directly with a custom model (`best.pt`) or falls back to standard vehicle detection (`yolov8n.pt`) if no custom weights are found.
- **Multimodal AI OCR (Google Gemini)**: Analyzes vehicle or plate bounding box crops to accurately extract alphanumeric strings.
- **Geocoding Alerts**: Automatically resolves current geographic locations using the IP geocoder to log where stolen vehicles are spotted.
- **Integrated Directory**: Create, list, and search for stolen vehicle reports in the local CSV database.

---

## Project Structure

```
stolen-vehicle-detection/
├── app.py                     # Streamlit frontend application
├── requirements.txt           # Python library requirements
├── README.md                  # Setup and execution guide
├── data/
│   └── stolen_vehicles.csv    # Local CSV database of stolen license plates
└── utils/
    ├── __init__.py
    ├── database.py            # CSV CRUD operations and search utilities
    ├── location.py            # Geocoder geolocation fetching helper
    ├── ocr.py                 # Google Gemini API configuration and OCR functions
    └── detector.py            # YOLO inference, crop generation, and frame loops
```

---

## Setup Instructions

### 1. Prerequisite Installations
Ensure you have Python 3.8+ installed. Navigate to the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
You need a Google Gemini API Key. Set the `GEMINI_API_KEY` environment variable in your terminal:

**Windows PowerShell**:
```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

**Windows CMD (Command Prompt)**:
```cmd
set GEMINI_API_KEY=your_api_key_here
```

**Linux / macOS**:
```bash
export GEMINI_API_KEY='your_api_key_here'
```

### 3. Model Weights (`best.pt` or fallback)
- **Custom Model**: If you have a custom-trained YOLOv8 license plate detector model, rename it to `best.pt` and place it in the root folder.
- **Auto Fallback**: If `best.pt` is missing, the system automatically falls back to `yolov8n.pt`. In fallback mode, YOLO detects vehicles (cars, motorcycles, buses, trucks), and Gemini crops the vehicle and uses its vision capability to locate and read the license plate.

---

## Running the Application

To launch the Streamlit server:
```bash
streamlit run app.py
```
This command opens the application in your default web browser (typically at `http://localhost:8501`).
