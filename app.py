import streamlit as st
import numpy as np
import pandas as pd
import time
import os
from PIL import Image
from datetime import datetime
import cv2

# Import custom utilities
from utils.database import load_database, register_vehicle
from utils.detector import load_yolo_model, process_image, process_video_stream
from utils.location import get_current_location

def main():
    st.set_page_config(
        page_title="Stolen Vehicle Detection System",
        page_icon="🚗",
        layout="wide"
    )
    
    # Verify Gemini API key availability
    api_key = os.environ.get("GEMINI_API_KEY")
    has_gemini = api_key is not None and len(api_key.strip()) > 0
    
    # Initialize/load database
    stolen_db = load_database()
    
    # Sidebar Navigation
    st.sidebar.title("🚔 Navigation")
    app_mode = st.sidebar.selectbox(
        "Choose Mode", 
        ["Home", "Register Stolen Vehicle", "Detection Dashboard"]
    )
    
    # Sidebar Engine Status
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 YOLO Detection Engine")
    
    # Initialize YOLO Model
    model = None
    model_name = "best.pt"
    
    # Load model if detection is selected
    if app_mode in ["Detection Dashboard"]:
        try:
            with st.spinner("Loading YOLO neural network..."):
                model, model_name = load_yolo_model("best.pt")
                
            if model_name == "best.pt":
                st.sidebar.success("✅ Custom Plate Detector Loaded (best.pt)")
            else:
                st.sidebar.warning("⚠️ COCO Vehicle Detector Fallback Mode (yolov8n.pt)")
                ocr_name = "Gemini multimodal" if has_gemini else "EasyOCR local"
                st.sidebar.info(
                    f"Note: In fallback mode, the app detects vehicles (cars/motorcycles/trucks) and uses "
                    f"{ocr_name} capability to find and read the license plate from the cropped vehicle."
                )
        except Exception as e:
            st.sidebar.error(f"❌ Model Load Error: {str(e)}")
            st.stop()
            
    # Sidebar OCR Engine Status
    st.sidebar.subheader("🔍 OCR Text Extraction")
    if has_gemini:
        st.sidebar.success("☁️ Google Gemini AI (Cloud Mode)")
    else:
        st.sidebar.info("💻 EasyOCR (Local Offline Mode - Free)")
        st.sidebar.caption("To use high-accuracy Gemini, set the GEMINI_API_KEY environment variable.")
            
    # Home Page
    if app_mode == "Home":
        st.title("🚓 Stolen Vehicle Detection System")
        st.write("""
        ### AI-Powered Traffic Monitoring & Stolen Vehicle Recovery
        
        This system combines edge-based object detection (YOLOv8) with advanced OCR 
        to perform license plate extraction and match plates against a real-time stolen vehicle database.
        
        #### Core Capabilities:
        - ⚡ **YOLO Plate/Vehicle Detection**: Automatically identifies vehicles or plates in images and video streams.
        - 🤖 **Hybrid OCR Engine**: Uses Google's Gemini models for high-accuracy cloud-based recognition, or runs fully offline using EasyOCR locally on your machine.
        - 📍 **Real-time Geolocation Logging**: Tracks and maps where suspected stolen vehicles are identified via IP-based location tagging.
        - 🗄️ **Integrated Database**: Easily register, remove, and manage details of reported stolen vehicles.
        """)
        
        # Fast metrics
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Tracked Stolen Vehicles", value=len(stolen_db))
        with col2:
            active_ocr_processor = "Google Gemini 1.5 Flash" if has_gemini else "Local EasyOCR (Offline)"
            st.metric(label="Active OCR Processor", value=active_ocr_processor)
            
        st.info("💡 Use the sidebar on the left to navigate to the Registration or Detection Dashboard.")
        
    # Register Stolen Vehicle Page
    elif app_mode == "Register Stolen Vehicle":
        st.title("📝 Register Stolen Vehicle")
        st.write("Add a new vehicle to the database to enable real-time detection alerts.")
        
        with st.form("register_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                license_plate = st.text_input("License Plate Number *", help="E.g., MH12AB1234, DL3CAN5678").upper()
                make = st.text_input("Vehicle Make", placeholder="Toyota, Honda, Ford, etc.")
                model_val = st.text_input("Vehicle Model", placeholder="Corolla, Civic, Mustang, etc.")
                color = st.text_input("Vehicle Color", placeholder="White, Black, Red, etc.")
            with col2:
                owner = st.text_input("Owner Name")
                contact = st.text_input("Contact Information (Phone / Email)")
                reported_date = st.date_input("Date Reported Stolen", value=datetime.today())
                
            submit_button = st.form_submit_button("Register Stolen Vehicle")
            
            if submit_button:
                if license_plate:
                    # Clean input
                    clean_plate = license_plate.replace(" ", "").strip()
                    
                    # Update database
                    stolen_db = register_vehicle(
                        stolen_db,
                        clean_plate,
                        make,
                        model_val,
                        color,
                        owner,
                        contact,
                        reported_date.strftime("%Y-%m-%d")
                    )
                    st.success(f"✅ Success! Vehicle with license plate **{clean_plate}** registered successfully.")
                else:
                    st.error("Error: License Plate Number is a required field.")
                    
        # Display current database table
        st.subheader("📋 Active Stolen Vehicle Directory")
        if not stolen_db.empty:
            st.dataframe(stolen_db, use_container_width=True)
        else:
            st.info("The database is currently empty. Please register a vehicle to begin tracking.")
            
    # Detection Dashboard Page
    elif app_mode == "Detection Dashboard":
        st.title("🔍 Real-time Detection Dashboard")
        
        detection_mode = st.radio(
            "Select Input Source", 
            ["Image Upload", "Video File Upload", "Live Webcam Stream"],
            horizontal=True
        )
        
        # Placeholders for video/webcam frame loops
        stframe = st.empty()
        details_placeholder = st.empty()
        
        # Image Mode
        if detection_mode == "Image Upload":
            uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                
                col_orig, col_res = st.columns(2)
                
                with col_orig:
                    st.subheader("Original Image")
                    st.image(image, use_container_width=True)
                    
                # Process button
                if st.button("Run License Plate Scanner", type="primary"):
                    with st.spinner("Processing image through YOLO & Gemini OCR..."):
                        processed_img, stolen_vehicles = process_image(
                            np.array(image), model, model_name, stolen_db
                        )
                        
                    with col_res:
                        st.subheader("Detection Results")
                        st.image(processed_img, channels="BGR", use_container_width=True)
                        
                    # Output Alerts
                    if stolen_vehicles:
                        st.markdown("---")
                        st.subheader("🚨 Stolen Vehicles Detected")
                        
                        for vehicle in stolen_vehicles:
                            st.error(f"⚠️ **STOLEN VEHICLE DETECTED: {vehicle['license_plate']}**")
                            
                            c1, c2 = st.columns([1, 1])
                            with c1:
                                st.write(f"**Make / Model:** {vehicle['make']} {vehicle['model']}")
                                st.write(f"**Color:** {vehicle['color']}")
                                st.write(f"**Owner:** {vehicle['owner']}")
                                st.write(f"**Reported Date:** {vehicle['reported_on']}")
                                st.write(f"**Last Seen Location:** {vehicle['detected_location']}")
                                st.write(f"**Detection Time:** {vehicle['timestamp']}")
                            with c2:
                                if vehicle['coordinates']:
                                    lat, lng = vehicle['coordinates']
                                    map_data = pd.DataFrame({'lat': [lat], 'lon': [lng]})
                                    st.map(map_data, zoom=12)
                    else:
                        st.success("✅ Clean Scan: No registered stolen vehicles detected in this image.")
                        
        # Video Mode
        elif detection_mode == "Video File Upload":
            uploaded_file = st.file_uploader("Upload video file...", type=["mp4", "avi", "mov"])
            
            if uploaded_file is not None:
                # Save uploaded file temporarily
                os.makedirs("temp", exist_ok=True)
                temp_file = os.path.join("temp", "temp_video.mp4")
                
                with open(temp_file, "wb") as f:
                    f.write(uploaded_file.read())
                
                process_rate = st.slider("Gemini Scan Rate (Process every Nth frame)", min_value=5, max_value=60, value=15, step=5)
                
                if st.button("Start Video Analysis", type="primary"):
                    st.info("Analyzing video... Detected vehicles are checked against the database.")
                    
                    try:
                        # Process video stream using generator
                        for frame, alerts in process_video_stream(temp_file, model, model_name, stolen_db, process_rate):
                            # Render current frame
                            stframe.image(frame, channels="BGR", use_container_width=True)
                            
                            # Render alerts if any
                            if alerts:
                                with details_placeholder.container():
                                    for vehicle in alerts:
                                        st.error(f"🚨 **STOLEN VEHICLE DETECTED: {vehicle['license_plate']}**")
                                        st.write(f"🚗 {vehicle['color']} {vehicle['make']} {vehicle['model']} - Owner: {vehicle['owner']}")
                                        st.write(f"📍 City: {vehicle['detected_location']} | Time: {vehicle['timestamp']}")
                                        if vehicle['coordinates']:
                                            lat, lng = vehicle['coordinates']
                                            st.map(pd.DataFrame({'lat': [lat], 'lon': [lng]}), zoom=11)
                            
                            # Small sleep to stabilize frame rendering rate
                            time.sleep(0.03)
                            
                        st.success("Video processing complete!")
                    finally:
                        # Clean up temp file
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                            
        # Webcam Mode
        elif detection_mode == "Live Webcam Stream":
            st.info("Webcam requires local browser permissions. Frame rates are throttled to conserve API usage.")
            
            if 'webcam_active' not in st.session_state:
                st.session_state.webcam_active = False
                
            col1, col2 = st.columns(2)
            with col1:
                start_webcam = st.button("📹 Start Webcam feed", key="start_webcam")
            with col2:
                stop_webcam = st.button("🛑 Stop Feed", key="stop_webcam")
                
            if start_webcam:
                st.session_state.webcam_active = True
            if stop_webcam:
                st.session_state.webcam_active = False
                
            if st.session_state.webcam_active:
                cap = cv2.VideoCapture(0)
                
                if not cap.isOpened():
                    st.error("Could not connect to camera device.")
                    st.session_state.webcam_active = False
                else:
                    status_banner = st.empty()
                    status_banner.info("Webcam active. Processing frames...")
                    
                    frame_count = 0
                    process_rate = 15  # Process every 15th frame
                    
                    try:
                        while st.session_state.webcam_active:
                            ret, frame = cap.read()
                            if not ret:
                                st.error("Failed to capture video frames.")
                                break
                                
                            frame_count += 1
                            
                            if frame_count % process_rate == 0:
                                # Run inference + OCR on key frames
                                processed_frame, alerts = process_image(frame, model, model_name, stolen_db)
                                stframe.image(processed_frame, channels="BGR", use_container_width=True)
                                
                                if alerts:
                                    with details_placeholder.container():
                                        for vehicle in alerts:
                                            st.error(f"🚨 **STOLEN VEHICLE ALERT: {vehicle['license_plate']}**")
                                            st.write(f"🚗 {vehicle['color']} {vehicle['make']} {vehicle['model']} | Owner: {vehicle['owner']}")
                                            st.write(f"📍 Location: {vehicle['detected_location']} at {vehicle['timestamp']}")
                                            if vehicle['coordinates']:
                                                lat, lng = vehicle['coordinates']
                                                st.map(pd.DataFrame({'lat': [lat], 'lon': [lng]}), zoom=12)
                            else:
                                # Render raw frame (zero API cost)
                                stframe.image(frame, channels="BGR", use_container_width=True)
                                
                            # Small sleep
                            time.sleep(0.02)
                    finally:
                        cap.release()
                        status_banner.info("Webcam stream stopped.")

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.caption("Stolen Vehicle Detection System © 2026")

if __name__ == "__main__":
    main()
