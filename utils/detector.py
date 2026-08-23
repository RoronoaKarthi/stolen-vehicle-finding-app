import os
import cv2
import numpy as np
from datetime import datetime
from PIL import Image
from ultralytics import YOLO
import logging

from utils.ocr import perform_ocr_with_gemini
from utils.database import check_stolen_vehicle
from utils.location import get_current_location

logger = logging.getLogger(__name__)

# In-memory cache for YOLO models to avoid loading them repeatedly
_model_cache = {}

def load_yolo_model(model_path="best.pt"):
    """
    Loads the YOLO model. If the specified model path does not exist,
    falls back to downloading/using 'yolov8n.pt' (general COCO vehicle detector).
    
    Args:
        model_path (str): Path to the target model file.
        
    Returns:
        tuple: (YOLO, str) representing the model instance and the active model name.
    """
    global _model_cache
    if model_path in _model_cache:
        return _model_cache[model_path], model_path

    active_path = model_path
    if not os.path.exists(model_path) and model_path == "best.pt":
        active_path = "yolov8n.pt"
        logger.warning(f"Custom model '{model_path}' not found. Falling back to '{active_path}'.")

    try:
        # Ultralytics will automatically download yolov8n.pt if it doesn't exist locally
        model = YOLO(active_path)
        _model_cache[model_path] = model
        return model, active_path
    except Exception as e:
        logger.error(f"Failed to load YOLO model: {str(e)}")
        raise RuntimeError(f"Could not load YOLO model: {str(e)}")

def process_image(image, model, model_name, stolen_db):
    """
    Runs YOLO detection on an image, performs license plate OCR via Gemini on 
    bounding box crops, and checks them against the database.
    
    Args:
        image (np.ndarray or PIL.Image): Input image.
        model (YOLO): Loaded YOLO model.
        model_name (str): Name of the loaded model (e.g. 'best.pt' or 'yolov8n.pt').
        stolen_db (pd.DataFrame): Stolen vehicle database.
        
    Returns:
        tuple: (processed_image, list_of_stolen_vehicles) where:
            - processed_image is the BGR image with boxes and labels drawn.
            - list_of_stolen_vehicles contains dictionaries of detected stolen vehicle metadata.
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        img = np.array(image)
        # Convert RGB back to BGR for OpenCV consistency
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = image.copy()
        
    img_display = img.copy()
    
    # Fallback mode check
    is_fallback = (model_name == "yolov8n.pt")
    
    # Run YOLO detection
    if is_fallback:
        # Detect vehicles: 2: car, 3: motorcycle, 5: bus, 7: truck
        results = model(img, classes=[2, 3, 5, 7], verbose=False)
    else:
        # Custom model (best.pt) detects plates directly
        results = model(img, verbose=False)
        
    stolen_vehicles_found = []
    
    # Process detections
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            if is_fallback:
                # Image contains the whole vehicle, so Gemini needs to locate and read the plate inside it
                license_plate = perform_ocr_with_gemini(img, [x1, y1, x2, y2], is_vehicle_crop=True)
            else:
                # Bounding box is already cropped on the license plate
                license_plate = perform_ocr_with_gemini(img, [x1, y1, x2, y2], is_vehicle_crop=False)
                
            if not license_plate:
                continue
                
            is_stolen, vehicle_details = check_stolen_vehicle(license_plate, stolen_db)
            
            # Setup visualization parameters
            color = (0, 0, 255) if is_stolen else (0, 255, 0) # Red for stolen, Green for clear (BGR)
            cv2.rectangle(img_display, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            status = "STOLEN" if is_stolen else "CLEAR"
            label = f"{license_plate} - {status}"
            cv2.putText(img_display, label, (int(x1), int(y1) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            if is_stolen:
                coords, city = get_current_location()
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                stolen_vehicles_found.append({
                    "license_plate": license_plate,
                    "make": vehicle_details["make"],
                    "model": vehicle_details["model"],
                    "color": vehicle_details["color"],
                    "owner": vehicle_details["owner"],
                    "reported_on": vehicle_details["reported_on"],
                    "detected_location": city,
                    "coordinates": coords,
                    "timestamp": timestamp
                })
                
    return img_display, stolen_vehicles_found

def process_video_stream(video_path, model, model_name, stolen_db, process_every_n_frames=15):
    """
    Generator that decodes a video and yields processed frames.
    
    Args:
        video_path (str): Path to the video file.
        model (YOLO): Loaded YOLO model.
        model_name (str): Active model filename.
        stolen_db (pd.DataFrame): Stolen vehicle database.
        process_every_n_frames (int): Frame skipping rate to reduce Gemini API queries.
        
    Yields:
        tuple: (processed_frame, list_of_stolen_vehicles)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Error opening video source: {video_path}")
        return
        
    frame_count = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            if frame_count % process_every_n_frames == 0:
                processed_frame, stolen_vehicles = process_image(frame, model, model_name, stolen_db)
                yield processed_frame, stolen_vehicles
            else:
                yield frame, []
    finally:
        cap.release()
