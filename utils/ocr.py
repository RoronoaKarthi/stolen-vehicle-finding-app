import os
import cv2
import numpy as np
from PIL import Image
import google.generativeai as genai
import logging

logger = logging.getLogger(__name__)

# State variables
_api_initialized = False
_easyocr_reader = None

def initialize_gemini_api():
    """
    Configures the Google Gemini API using the GEMINI_API_KEY environment variable.
    
    Returns:
        bool: True if initialized successfully, False otherwise.
    """
    global _api_initialized
    if _api_initialized:
        return True
        
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return False
    
    try:
        genai.configure(api_key=api_key)
        _api_initialized = True
        return True
    except Exception as e:
        logger.error(f"Failed to configure Gemini: {str(e)}")
        return False

def get_easyocr_reader():
    """
    Loads and caches the EasyOCR Reader in memory.
    
    Returns:
        easyocr.Reader: Cached reader instance, or None if load fails.
    """
    global _easyocr_reader
    if _easyocr_reader is not None:
        return _easyocr_reader
    try:
        import easyocr
        # Initialize for English characters (loads models on first call)
        # It automatically detects and uses CUDA GPU if available via PyTorch
        _easyocr_reader = easyocr.Reader(['en'], gpu=True)
        return _easyocr_reader
    except ImportError:
        logger.error("EasyOCR package is not installed. Install via: pip install easyocr")
        return None
    except Exception as e:
        logger.error(f"Failed to initialize EasyOCR: {str(e)}")
        return None

def perform_ocr_with_gemini(img, coordinates=None, is_vehicle_crop=False):
    """
    Performs OCR on a cropped area (license plate or full vehicle).
    Falls back to local offline EasyOCR if the Gemini API key is not configured.
    
    Args:
        img (np.ndarray): The source image.
        coordinates (list, optional): Bounding box coordinates [x1, y1, x2, y2]. 
        is_vehicle_crop (bool, optional): If True, indicates the image contains the whole vehicle.
                                          
    Returns:
        str: The extracted license plate text, or an empty string.
    """
    try:
        # Perform crop if coordinates are provided
        if coordinates is not None:
            x1, y1, x2, y2 = map(int, coordinates)
            height, width = img.shape[:2]
            
            # Apply padding to avoid clipping characters
            padding = 10
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(width, x2 + padding)
            y2_pad = min(height, y2 + padding)
            
            cropped_img = img[y1_pad:y2_pad, x1_pad:x2_pad]
        else:
            cropped_img = img

        if cropped_img.size == 0:
            return ""

        # Check if Google Gemini API key is available
        if initialize_gemini_api():
            # Convert to PIL Image for Gemini Multimodal API
            pil_image = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
            model = genai.GenerativeModel('gemini-1.5-flash')
            
            if is_vehicle_crop:
                prompt = (
                    "Locate the license plate on this vehicle and extract the text from it. "
                    "Output ONLY the license plate letters/numbers, with no spaces, symbols, "
                    "or additional text."
                )
            else:
                prompt = (
                    "Extract the text from this license plate. "
                    "Output ONLY the license plate letters/numbers, with no spaces, symbols, "
                    "or additional text."
                )
                
            response = model.generate_content([pil_image, prompt])
            license_plate = response.text.strip().replace(" ", "").upper()
            logger.info(f"Gemini API OCR result: {license_plate}")
            return license_plate
            
        else:
            # FALLBACK: Use local, free, offline EasyOCR
            reader = get_easyocr_reader()
            if reader is None:
                logger.warning("No OCR engine available. Install easyocr or configure GEMINI_API_KEY.")
                return ""
            
            # If in fallback mode, we are cropping a whole vehicle.
            # Local EasyOCR works best on close-up plate crops, so we run OCR on the vehicle crop.
            # EasyOCR returns list of tuples: (bounding_box, text, confidence)
            results = reader.readtext(cropped_img)
            
            # Extract detected texts
            text_results = []
            for res in results:
                text = res[1].strip().replace(" ", "").upper()
                # Simple heuristic filter to avoid noise (e.g. car brand names, tail light shapes)
                # Keep text containing alphanumeric elements and length >= 3
                if len(text) >= 3:
                    text_results.append(text)
            
            # Join detected texts or pick the one that matches our alphanumeric plate format
            if text_results:
                # If we found multiple texts (e.g. state name + plate number), join them or pick the longest/most confident
                # For simplicity, we join them or pick the first candidate
                license_plate = "".join(text_results)
                logger.info(f"Local EasyOCR result: {license_plate}")
                return license_plate
            
            return ""
        
    except Exception as e:
        logger.error(f"OCR Error: {str(e)}")
        return ""
