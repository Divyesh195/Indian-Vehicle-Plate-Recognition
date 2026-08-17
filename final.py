import streamlit as st
import cv2
import numpy as np
import pandas as pd
import pytesseract
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
import easyocr
import re
import time
import io
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import os
import tempfile

from blank_image_detector import detect_blank_image
pytesseract.pytesseract.tesseract_cmd = r'"C:\Users\Divyesh Parmar\Downloads\Tesserect OCR\tesseract.exe'


#Define the Image height and width
INPUT_WIDTH =  640
INPUT_HEIGHT = 640

# load YOLO model
net = cv2.dnn.readNetFromONNX('./best.onnx')
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


def get_detections(img, net):
    # 1. CONVERT IMAGE TO YOLO FORMAT
    image = np.array(img)
    
    # Ensure the image has three channels (remove alpha channel if present)
    if image.shape[2] == 4:
        image = image[:, :, :3]
    
    row, col, _ = image.shape  # Extract row, column, and channels of image

    max_rc = max(row, col)  # Calculate max number of rows and cols
    input_image = np.zeros((max_rc, max_rc, 3), dtype=np.uint8)
    input_image[0:row, 0:col, :] = image  # Assign values to the channels

    # 2. GET PREDICTION FROM YOLO MODEL
    blob = cv2.dnn.blobFromImage(input_image, 1/255.0, (INPUT_WIDTH, INPUT_HEIGHT), swapRB=True, crop=False)
    net.setInput(blob)
    preds = net.forward()
    detections = preds[0]

    return input_image, detections

def non_maximum_supression(input_image,detections):
    
    '''
    This function takes the preprocessed image (input_image) and the raw detections obtained from the YOLO model 
    (detections) and performs non-maximum suppression (NMS) to filter out redundant detections.
    '''
    
    # 3. FILTER DETECTIONS BASED ON CONFIDENCE AND PROBABILIY SCORE
    
    # center x, center y, w , h, conf, proba
    boxes = []
    confidences = []

    image_w, image_h = input_image.shape[:2]
    x_factor = image_w/INPUT_WIDTH #x_factor and y_factor are scaling factors to adjust bounding box coordinates based on the original image dimensions.
    y_factor = image_h/INPUT_HEIGHT

    
    #The confidence score indicates how sure the model is that the box contains an object and also how accurate it thinks the box is that predicts
    for i in range(len(detections)):
        row = detections[i]
        confidence = row[4] # confidence of detecting license plate
        if confidence > 0.4:
            class_score = row[5] # probability score of license plate
            if class_score > 0.25:
                cx, cy , w, h = row[0:4]

                left = int((cx - 0.5*w)*x_factor)
                top = int((cy-0.5*h)*y_factor)
                width = int(w*x_factor)
                height = int(h*y_factor)
                box = np.array([left,top,width,height])

                confidences.append(confidence)
                boxes.append(box)

    # CLEAN
    boxes_np = np.array(boxes).tolist()
    confidences_np = np.array(confidences).tolist()
    
    # NMS
    index = cv2.dnn.NMSBoxes(boxes_np,confidences_np,0.25,0.45)
    
    return boxes_np, confidences_np, index

def drawings(image, boxes_np, confidences_np, index):
    # Drawings
    image_draw = image.copy()
    image_draw = np.array(image_draw)# Create a copy to avoid modifying the original image
    for ind in index:
        x, y, w, h = boxes_np[ind]
        bb_conf = confidences_np[ind]
        conf_text = 'plate: {:.0f}%'.format(bb_conf * 100)

        cv2.rectangle(image_draw, (int(x), int(y)), (int(x+w), int(y+h)), (255, 0, 255), 2)
        cv2.rectangle(image_draw, (int(x), int(y-30)), (int(x+w), int(y)), (255, 0, 255), -1)
        cv2.rectangle(image_draw, (int(x), int(y+h)), (int(x+w), int(y+h+25)), (0, 0, 0), -1)

        cv2.putText(image_draw, conf_text, (int(x), int(y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    return image_draw

def yolo_predictions(img, net):
    # Step 1: Get detections
    input_image, detections = get_detections(img, net)
    
    # Step 2: Non-Maximum Suppression
    boxes_np, confidences_np, index = non_maximum_supression(input_image, detections)
    
    # Step 3: Drawings
    result_img = drawings(img, boxes_np, confidences_np, index)
    
    # Extract bounding box coordinates
    bounding_box_coords = [boxes_np[i] for i in index]
    
    return result_img, bounding_box_coords

#Crop the image 
def crop_image(img, x, y, width, height):
        
    # Convert the image array to a Pillow Image object
    pil_img = Image.fromarray(img)

    # Crop the image using the provided coordinates
    cropped_img = pil_img.crop((x, y, x + width, y + height))

    # Convert the cropped image back to a NumPy array
    cropped_img_array = np.array(cropped_img)
    
    return cropped_img_array

#Function to enhance the number plate image

def enhance_plate_np(img_np: np.ndarray, method: str = 'balanced') -> np.ndarray:
    # Convert NumPy → PIL (assume RGB ordering; swap channels if BGR)
    pil = Image.fromarray(img_np)

    # Ensure RGB mode
    if pil.mode != 'RGB':
        pil = pil.convert('RGB')

    # Choose enhancement
    if method == 'bright_lights':
        out_pil = _enhance_bright_lights(pil)
    elif method == 'low_contrast':
        out_pil = _enhance_low_contrast(pil)
    else:
        out_pil = _enhance_balanced(pil)

    # Return PIL → NumPy
    return np.array(out_pil)


def _enhance_balanced(img: Image.Image) -> Image.Image:
    img = ImageOps.autocontrast(img, cutoff=2)
    img = _gamma_correct(img, 0.7)
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=3))
    return ImageEnhance.Sharpness(img).enhance(1.8)


def _enhance_bright_lights(img: Image.Image) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    arr = _tone_map(arr, threshold=200)
    img2 = Image.fromarray(arr.clip(0,255).astype('uint8'))
    img2 = ImageOps.autocontrast(img2, cutoff=1)
    img2 = _gamma_correct(img2, 0.6)
    img2 = ImageEnhance.Contrast(img2).enhance(1.8)
    img2 = img2.filter(ImageFilter.UnsharpMask(radius=2, percent=200, threshold=2))
    return ImageEnhance.Sharpness(img2).enhance(2.2)


def _enhance_low_contrast(img: Image.Image) -> Image.Image:
    img2 = ImageOps.equalize(img)
    img2 = ImageEnhance.Brightness(img2).enhance(1.2)
    img2 = ImageEnhance.Contrast(img2).enhance(1.8)
    return ImageEnhance.Sharpness(img2).enhance(2.2)


def _gamma_correct(img: Image.Image, gamma: float) -> Image.Image:
    if gamma == 1.0:
        return img
    inv = 1.0 / gamma
    lut = [int(((i / 255.0) ** inv) * 255) for i in range(256)]
    if img.mode == 'RGB':
        r, g, b = img.split()
        return Image.merge('RGB', (r.point(lut), g.point(lut), b.point(lut)))
    return img.point(lut)


def _tone_map(arr: np.ndarray, threshold: int) -> np.ndarray:
    """
    Simple tone mapping to compress highlights.
    arr: H×W×3 float32 in [0,255]
    """
    norm = arr / 255.0
    t = threshold / 255.0
    mapped = np.where(norm > t, t + (norm - t) * 0.3, norm)
    return mapped * 255.0

#Best for stacked number plates
def tr_ocr_split_horizontally(image_array):
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-printed")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-printed")
    
    # Convert to PIL image
    img = Image.fromarray(image_array).convert("RGB")
    
    # Split image horizontally into two parts
    height, width = image_array.shape[:2]
    mid_height = height // 2
    
    # Top half
    top_half = image_array[:mid_height, :]
    top_pil = Image.fromarray(top_half).convert("RGB")
    
    # Bottom half
    bottom_half = image_array[mid_height:, :]
    bottom_pil = Image.fromarray(bottom_half).convert("RGB")
    
    all_texts = []
    
    # Process each half
    for half_img in [top_pil, bottom_pil]:
        pixel_values = processor(images=half_img, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        if text.strip():  # Only add non-empty text
            all_texts.append(text.strip())
    
    return all_texts

#IF split_horizontal is not working then this is last resort
def easy_ocr_image_from_array(image_array):
    # Initialize EasyOCR reader for detection only
    reader = easyocr.Reader(['en'], gpu=True)  # Set gpu=False if no GPU
    
    # Initialize TrOCR
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-printed")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-printed")
    
    # Detect text regions
    results = reader.readtext(image_array)
    
    all_texts = []
    for (bbox, _, confidence) in results:
        if confidence > 0.5:  # Filter by confidence
            # Extract bounding box coordinates
            (top_left, top_right, bottom_right, bottom_left) = bbox
            
            # Get crop coordinates
            x_min = int(min([p[0] for p in bbox]))
            y_min = int(min([p[1] for p in bbox]))
            x_max = int(max([p[0] for p in bbox]))
            y_max = int(max([p[1] for p in bbox]))
            
            # Crop the text region
            cropped = image_array[y_min:y_max, x_min:x_max]
            cropped_pil = Image.fromarray(cropped).convert("RGB")
            
            # Apply TrOCR
            pixel_values = processor(images=cropped_pil, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values)
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            all_texts.append(text.strip())
    
    return all_texts

#Best for single line number plates
def tr_ocr_image_from_array(image_array):
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-printed")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-printed")

    def tr_ocr_image(src_img):
        pixel_values = processor(images=src_img, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)
        # return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return processor.batch_decode(generated_ids, skip_special_tokens=True)

    # Convert the image array to a PIL image
    img = Image.fromarray(image_array).convert("RGB")

    # Perform OCR on the image
    return tr_ocr_image(img)

#Function to detect single line plate
def extract_text(cropped_image):
    extracted_text = tr_ocr_image_from_array(cropped_image)
    temp_text = " ".join(extracted_text)
    if len(temp_text) < 8:
        placeholder = st.empty()
        placeholder.write(f"Number plate is not valid, {temp_text}")
        time.sleep(5) 
        placeholder.empty()
        #Function to detect stacked plate
        extracted_text = tr_ocr_split_horizontally(cropped_image)
        temp_text = " ".join(extracted_text)
        if len(temp_text) < 8:
            placeholder = st.empty()
            placeholder.write(f"Number plate is not valid, {temp_text}")
            time.sleep(5)
            placeholder.empty()
            #Function to detect using easy ocr (last resort)
            extracted_text = easy_ocr_image_from_array(cropped_image)
    return extracted_text
    
#function to check if extracted text is number plate or not
def is_indian_number_plate(text):
    import re
    
    # Input validation
    if not text or not isinstance(text, str):
        return False
    
    # Normalize input: remove extra whitespace and convert to uppercase
    text = text.strip().upper()
    
    # Valid Indian state and Union Territory codes as per RTO regulations
    valid_state_codes = {
        # States
        "AP", "AR", "AS", "BR", "CG", "GA", "GJ", "HR", "HP", "JH",
        "KA", "KL", "MP", "MH", "MN", "ML", "MZ", "NL", "OD", "PB", 
        "RJ", "SK", "TN", "TS", "TR", "UP", "UK", "WB",
        # Union Territories
        "AN", "CH", "DN", "DD", "LD", "DL", "PY", "JK", "LA"
    }
    
    # Regular expressions for standard Indian number plates
    # Handles both numeric and alphanumeric RTO codes
    standard_patterns = [
        # With separators (spaces or hyphens): XX ## YY ####
        r'^([A-Z]{2})[\s-]([0-9]{1,2}[A-HJ-NP-Z]?)[\s-]([A-HJ-NP-Z]{1,2})[\s-]([0-9]{1,4})$',
        # Compact format: XX##YY####  
        r'^([A-Z]{2})([0-9]{1,2}[A-HJ-NP-Z]?)([A-HJ-NP-Z]{1,2})([0-9]{1,4})$'
    ]
    
    # Regular expressions for BH (Bharat) series number plates
    bh_patterns = [
        # With separators: ## BH #### YY
        r'^([0-9]{2})[\s-](BH)[\s-]([0-9]{4})[\s-]([A-HJ-NP-Z]{1,2})$',
        # Compact format: ##BH####YY
        r'^([0-9]{2})(BH)([0-9]{4})([A-HJ-NP-Z]{1,2})$'
    ]
    
    # Validate standard number plates
    for pattern in standard_patterns:
        match = re.match(pattern, text)
        if match:
            state_code, rto_code, series, number = match.groups()
            
            # Validate state code
            if state_code not in valid_state_codes:
                continue
            
            # Validate RTO code - extract numeric part (should be 1-99)
            rto_numeric = ''.join(c for c in rto_code if c.isdigit())
            if not rto_numeric or not (1 <= int(rto_numeric) <= 99):
                continue
                
            # Validate vehicle number (should be 1-9999)
            if not (1 <= int(number) <= 9999):
                continue
                
            return True
    
    # Validate BH series number plates
    for pattern in bh_patterns:
        match = re.match(pattern, text)
        if match:
            year, bh_code, number, series = match.groups()
            
            # Validate year (typically 21-35 for 2021-2035)
            if not (21 <= int(year) <= 35):
                continue
                
            # Validate vehicle number (should be 1-9999)
            if not (1 <= int(number) <= 9999):
                continue
                
            return True
    
    return False

#Function to correct state code of number plates
def correct_indian_state_code(text):

    if not text or not isinstance(text, str):
        return text
    
    # Normalize input
    text = text.strip().upper()
    
    if len(text) < 2:
        return text
    
    # Check if it's a BH series or other numeric start (don't modify)
    if text[:2].isdigit():
        return text
    
    # Complete list of valid Indian state and Union Territory codes
    valid_state_codes = {
        # States (28)
        "AP",  # Andhra Pradesh
        "AR",  # Arunachal Pradesh  
        "AS",  # Assam
        "BR",  # Bihar
        "CG",  # Chhattisgarh
        "GA",  # Goa
        "GJ",  # Gujarat
        "HR",  # Haryana
        "HP",  # Himachal Pradesh
        "JH",  # Jharkhand
        "KA",  # Karnataka
        "KL",  # Kerala
        "MP",  # Madhya Pradesh
        "MH",  # Maharashtra
        "MN",  # Manipur
        "ML",  # Meghalaya
        "MZ",  # Mizoram
        "NL",  # Nagaland
        "OD",  # Odisha
        "PB",  # Punjab
        "RJ",  # Rajasthan
        "SK",  # Sikkim
        "TN",  # Tamil Nadu
        "TG",  # Telangana
        "TS",  # Old Telengana
        "TR",  # Tripura
        "UP",  # Uttar Pradesh
        "UK",  # Uttarakhand
        "WB",  # West Bengal
        # Union Territories (8)
        "AN",  # Andaman and Nicobar Islands
        "CH",  # Chandigarh
        "DN",  # Dadra and Nagar Haveli
        "DD",  # Daman and Diu
        "LD",  # Lakshadweep
        "DL",  # Delhi
        "PY",  # Puducherry
        "JK",  # Jammu and Kashmir
        "LA"   # Ladakh
    }
    
    # Extract first 2 characters as potential state code
    potential_state_code = text[:2]
    
    # If already valid, return unchanged
    if potential_state_code in valid_state_codes:
        return text
    
    # Enhanced similarity calculation
    def calculate_similarity(s1, s2):
        """Calculate similarity between two strings with multiple factors"""
        if len(s1) != len(s2):
            return 0
        
        score = 0
        
        # Factor 1: Exact character matches at same position (highest weight)
        for i in range(len(s1)):
            if s1[i] == s2[i]:
                score += 4  # High score for exact position match
        
        # Factor 2: Character exists in string (medium weight)
        for char in s1:
            if char in s2:
                score += 1
        
        return score
    
    # Special case handling for common confusions
    special_mappings = {
        'GI': 'GJ',  # Gujarat (common typo)
        'NP': 'MP',  # Madhya Pradesh (N→M confusion)
        'BI': 'BR',  # Bihar (I→R confusion)
        'MI': 'MH',  # Maharashtra (I→H confusion)  
        'UI': 'UP',  # Uttar Pradesh (I→P confusion)
        'KI': 'KA',  # Karnataka (I→A confusion)
        'TI': 'TN',  # Tamil Nadu (I→N confusion)
        'DI': 'DL',  # Delhi (I→L confusion)
        'PI': 'PB',  # Punjab (I→B confusion)
        'RI': 'RJ',  # Rajasthan (I→J confusion)
        'WI': 'WB',  # West Bengal (I→B confusion)
        'GU': 'GJ',  # Gujarat (U→J confusion)
        'MU': 'MH',  # Maharashtra (U→H confusion)
        'KU': 'KA',  # Karnataka (U→A confusion)
        'OL' : 'DL', # Delhi (O→D confusion)
        'EL' : 'DL', # Delhi (E→D confusion)
        'CL' : 'DL', # Delhi (C→D confusion)
    }
    
    # Check special mappings first
    if potential_state_code in special_mappings:
        best_match = special_mappings[potential_state_code]
    else:
        # Find the best matching state code using similarity
        best_match = None
        best_score = -1
        
        for state_code in valid_state_codes:
            score = calculate_similarity(potential_state_code, state_code)
            if score > best_score:
                best_score = score
                best_match = state_code
        
        # Fallback if no good match found
        if best_score == 0:
            first_char = potential_state_code[0]
            fallback_mapping = {
                'A': 'AP', 'B': 'BR', 'C': 'CG', 'D': 'DL', 'E': 'GA', 'F': 'GA',
                'G': 'GJ', 'H': 'HR', 'I': 'JH', 'J': 'JK', 'K': 'KA', 'L': 'LD',
                'M': 'MH', 'N': 'NL', 'O': 'OD', 'P': 'PB', 'Q': 'RJ', 'R': 'RJ',
                'S': 'SK', 'T': 'TN', 'U': 'UP', 'V': 'WB', 'W': 'WB', 'X': 'UP',
                'Y': 'UP', 'Z': 'WB'
            }
            best_match = fallback_mapping.get(first_char, 'MH')
    
    # Replace the state code and return corrected text
    corrected_text = best_match + text[2:]
    return corrected_text

#Function to remove any special characters
def special_character_remover(raw_output):

    if not raw_output:
        return ""
    
    cleaned = re.sub(r'[^A-Za-z0-9]', '', raw_output)
    return cleaned
   
def correct_gujarat_number_plate(plate_string):
    """
    Corrects common OCR errors in Gujarat number plates.

    Args:
        plate_string (str): The extracted number plate string

    Returns:
        str or None: Corrected number plate string, or None if input is None

    Correction Rules:
    1. "GIO" followed by digit -> "GJ0" + remaining string
    2. "GI" followed by digit  -> "GJ"  + remaining string
    3. "GJO" followed by digit -> "GJ0" + remaining string
    """
    # Handle None input
    if plate_string is None:
        return None

    # Only process non-empty strings
    if not isinstance(plate_string, str) or len(plate_string) < 2:
        return plate_string

    # Standardize to uppercase and trim whitespace
    plate = plate_string.upper().strip()

    # Case 1: "GIO" + digit -> "GJ0"
    if plate.startswith("GIO") and len(plate) > 3 and plate[3].isdigit():
        return "GJ0" + plate[3:]

    # Case 2: "GI" + digit -> "GJ"
    elif plate.startswith("GI") and len(plate) > 2 and plate[2].isdigit():
        return "GJ" + plate[2:]

    # Case 3: "GJO" + digit -> "GJ0"
    elif plate.startswith("GJ") and len(plate) > 2 and plate[2] == "O" \
         and len(plate) > 3 and plate[3].isdigit():
        return "GJ0" + plate[3:]

    # No correction needed
    return plate_string

def unnecessary_character_remover(s: str) -> str:
    if s is None:
        return ""
    
    # Remove all whitespace
    text = re.sub(r"\s+", "", s)
    
    # Helper to extract trailing digit sequence
    def _get_trailing_digits(t: str) -> str:
        td = ""
        for ch in reversed(t):
            if ch.isdigit():
                td = ch + td
            else:
                break
        return td
    
    # Helper to limit trailing digits to at most 4
    def _limit_trailing(t: str) -> str:
        td = _get_trailing_digits(t)
        if len(td) > 4:
            prefix = t[: len(t) - len(td)]
            return prefix + td[:4]
        return t
    
    # First: trim any leading run of 3+ letters or digits
    def _trim(match):
        group = match.group(0)
        return group[-2:]
    
    trimmed = re.sub(r"^([A-Za-z]{3,}|\d{3,})", _trim, text)
    
    # Then: if the trimmed result is longer than 10, limit trailing digits
    if len(trimmed) > 10:
        return _limit_trailing(trimmed)
    
    # Otherwise, return as is
    return trimmed


def normalize_plate_prefix(s: str) -> str:
    if not s:
        return ""
    
    chars = list(s)
    
    # Helper function to convert letter to digit
    def letter_to_digit(char):
        if char == 'O':
            return '0'
        elif char == 'Z':
            return '4'
        elif char == 'S':
            return '5'
        elif char == 'I':
            return '1'
        elif char == 'B':
            return '8'
        elif char == 'G':
            return '6'
        elif char == 'T':
            return '7'
        elif char == 'D':
            return '0'
        return char
    
    # Helper function to convert digit to letter
    def digit_to_letter(char):
        if char == '8':
            return 'B'
        elif char == '2':
            return 'Z'
        elif char == '0':
            return 'O'
        elif char == '5':
            return 'S'
        elif char == '1':
            return 'I'
        elif char == '6':
            return 'G'
        elif char == '7':
            return 'T'
        elif char == '4':
            return 'A'
        return char
    
    # Rule 1: If chars[2] and chars[3] exist and are digits (after possible OCR naively)
    if len(chars) >= 4 and chars[2].isdigit() and chars[3].isdigit():
        # Fix letter slots (indices 0,1 and 4,5)
        for i in (0, 1):
            if i < len(chars):
                chars[i] = digit_to_letter(chars[i])
        
    # Rule 2: If first two are letters and positions 3 & 4 exist
    elif len(chars) >= 4 and chars[0].isalpha() and chars[1].isalpha():
        for i in (2, 3):
            chars[i] = letter_to_digit(chars[i])
    
    # Check 1: If first two positions have letters, ensure 3rd and 4th positions are digits
    if len(chars) >= 4:
        if chars[0].isalpha() and chars[1].isalpha():
            # Convert 3rd and 4th positions to digits if they're letters
            if chars[2].isalpha():
                chars[2] = letter_to_digit(chars[2])
            if chars[3].isalpha():
                chars[3] = letter_to_digit(chars[3])
    
    # Check 2: If 3rd and 4th are digits, ensure first two are letters
    if len(chars) >= 4:
        if chars[2].isdigit() and chars[3].isdigit():
            # Convert 1st and 2nd positions to letters if they're digits
            if chars[0].isdigit():
                chars[0] = digit_to_letter(chars[0])
            if chars[1].isdigit():
                chars[1] = digit_to_letter(chars[1])
    
    # Check 3: If length is 9 and last four positions are digits, ensure 5th position is letter
    if len(chars) == 9:
        if (len(chars) >= 8 and 
            chars[5].isdigit() and chars[6].isdigit() and 
            chars[7].isdigit() and chars[8].isdigit()):
            # Make sure 5th position (index 4) is a letter
            if chars[4].isdigit():
                chars[4] = digit_to_letter(chars[4])
    
    # Check 4: If length is 10 and last four positions are digits, ensure 5th and 6th positions are letters
    if len(chars) == 10:
        if (len(chars) >= 9 and 
            chars[6].isdigit() and chars[7].isdigit() and 
            chars[8].isdigit() and chars[9].isdigit()):
            # Make sure 5th position (index 4) is a letter
            if chars[4].isdigit():
                chars[4] = digit_to_letter(chars[4])
            # Make sure 6th position (index 5) is a letter
            if chars[5].isdigit():
                chars[5] = digit_to_letter(chars[5])
    
    
    # NEW Check 5: If length is 10 and last four positions are digits, ensure 3rd and 4th positions are digits
    if len(chars) == 10:
        if (len(chars) >= 9 and 
            chars[6].isdigit() and chars[7].isdigit() and 
            chars[8].isdigit() and chars[9].isdigit()):
            # Make sure 3rd position (index 2) is a digit
            if chars[2].isalpha():
                chars[2] = letter_to_digit(chars[2])
            # Make sure 4th position (index 3) is a digit
            if chars[3].isalpha():
                chars[3] = letter_to_digit(chars[3])
    
    
    return "".join(chars)

def verify_number_plate(s: str) -> str:
    # 1. Empty or too short
    if not s or len(s) < 5:
        return "not found"
    
    # 2. Truncate if too long
    if len(s) > 11:
        s = s[:10]
    
    # 3. Search for state code + numbers
    #    e.g. "KA01", "DL5", "MH12", etc.
    pattern = re.compile(r'[A-Z]{2}[0-9]+')
    match = pattern.search(s)
    
    if match:
        return s
    else:
        return "not found"

def is_bharat_series(plate: str) -> str:
    """
    Check if a plate is in the Bharat (BH) series format.
    Example: “22BH1234A”
    
    Logic:
    1. Strip whitespace.
    2. Slide a 4-character window over offsets 0 and 1:
       - If segment matches two digits followed by two letters, return from that offset onward.
    3. If no match, return the cleaned string.
    """
    if plate is None:
        return ""
    
    # Remove whitespace that might be detected as noise
    s = re.sub(r"\s+", "", plate)
    
    # Helper: two digits + two letters
    def _is_bh_segment(seg: str) -> bool:
        return len(seg) == 4 and seg[0:2].isdigit() and seg[2:4].isalpha()
    
    # Try offsets 0 and 1 only
    for offset in range(2):
        segment = s[offset : offset + 4]
        if _is_bh_segment(segment):
            return s[offset:]
    
    # No BH pattern found
    return None

def correct_bharat_plate(plate: str) -> str:
    """
    Given a cleaned BH-series plate string (e.g. “22BH1234A” or “22BH123A”),
    ensure that:
      - If length == 10, the last two characters are letters.
      - If length == 9, the last character is a letter.
    Digits in those positions are converted via digit_to_letter().
    """
    
    def digit_to_letter(char: str) -> str:
        return {
        '8': 'B',
        '2': 'Z',
        '0': 'O',
        '5': 'S',
        '1': 'I',
        '6': 'G',
        '7': 'T',
        '4': 'A',
        }.get(char, char)
    
    if plate is None:
        return ""
    
    # Strip whitespace
    s = re.sub(r"\s+", "", plate)
    chars = list(s)
    n = len(chars)
    
    # For 10-character plates: ensure last two are letters
    if n == 10:
        for i in (-2, -1):
            if chars[i].isdigit():
                chars[i] = digit_to_letter(chars[i])
    
    # For 9-character plates: ensure last one is a letter
    elif n == 9:
        if chars[-1].isdigit():
            chars[-1] = digit_to_letter(chars[-1])
    
    # Otherwise, leave unchanged
    return "".join(chars)

#Create a temporary folder to store the excel file
os.makedirs("temp", exist_ok=True)
TEMP_EXCEL = "temp/number_plate_data.xlsx"
def save_row_to_excel(row):
    """Append one row to the Excel file, creating if necessary."""
    columns = ["filename", "extracted_text"]  # add more columns if needed
    df_row = pd.DataFrame([row], columns=columns)
    if not os.path.exists(TEMP_EXCEL):
        df_row.to_excel(TEMP_EXCEL, index=False)
    else:
        # Open the workbook and append row
        with pd.ExcelWriter(TEMP_EXCEL, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
            startrow = writer.sheets['Sheet1'].max_row
            df_row.to_excel(writer, index=False, header=False, startrow=startrow)

def save_result_per_image(file_data):
    filename = file_data["filename"]
    df = pd.DataFrame([file_data])
    outpath = f"temp/{filename}.csv"
    df.to_csv(outpath, index=False)

def combine_temp_files():
    import glob
    files = glob.glob("temp/*.csv")
    dfs = [pd.read_csv(f) for f in files]
    final_df = pd.concat(dfs, ignore_index=True)
    final_df.to_excel("number_plate_data.xlsx", index=False)


def main():
    
    st.title("Automatic Number Plate Recognition (ANPR) App")
    st.write("Upload an image and let the app detect the vehicle number plate.")
    
    #Initialization of session state to store the number plate data
    if 'number_plate_data' not in st.session_state:
        st.session_state.number_plate_data = []
        
    uploaded_file = st.file_uploader("Choose an image ", type=["jpg", "jpeg", "png"])
    
    uploaded_files = st.file_uploader(
    "Select a folder containing images", 
    type=["jpg", "jpeg", "png"], 
    accept_multiple_files="directory",)
    
    # Code to detect the number plate from the uploaded files
    if uploaded_files:
        st.write(f"{len(uploaded_files)} files uploaded")
        for file in uploaded_files:
            st.image(file, caption=file.name, use_column_width=True)
            image = Image.open(file)
            x, y, width, height = 0, 0, 0, 0
            number_plate_img, coords = yolo_predictions(image, net)

            valid_number_plate_found = False

            final_output = "not found"

            if coords:
                # Iterate through all detected coordinates
                for i, coord in enumerate(coords):
                    x, y, width, height = coord
                    cropped_image = crop_image(np.array(number_plate_img), x, y, width, height)
                    
                    # Display the cropped image for current coordinate
                    st.image(cropped_image, caption=f"Detected Number Plate {i+1}", use_column_width=True)
                    
                    extracted_text = extract_text(cropped_image)
                    
                    # Code to display the extracted text
                    st.markdown(f"<span style='color:red; font-weight:bold'>Extracted text from detection {i+1}:</span>", unsafe_allow_html=True)
                    temp_text = " ".join(extracted_text)
                    st.write(f"Original output: {temp_text}")
                    
                    # Process the extracted text
                    processed_output = special_character_remover(temp_text)
                    verified_output = verify_number_plate(processed_output)
                    processed_output = correct_gujarat_number_plate(processed_output)
                    processed_output = unnecessary_character_remover(processed_output)
                    processed_output = normalize_plate_prefix(processed_output)
                    processed_output = correct_indian_state_code(processed_output)
                    
                    BH_series_output = is_bharat_series(processed_output)
                    if BH_series_output:
                        st.write(f"Detected as BH series")
                        st.write(f"Output Before BH validation: {processed_output}")
                        processed_output = correct_bharat_plate(BH_series_output)
                    
                    st.write(f"Output after validation: {processed_output}")
                    
                    # Check if this is a valid number plate (assuming verify_number_plate returns "not found" for invalid plates)
                    if verified_output != "not found":
                        final_output = processed_output
                        valid_number_plate_found = True
                        st.success(f"Valid number plate found in detection {i+1}!")
                        break
                    else:
                        st.warning(f"No valid number plate found in detection {i+1}, trying next...")
    
                # If no valid number plate was found in any detection
                if not valid_number_plate_found:
                    st.error("No valid number plate found in any of the detections.")
                
                # Store data in session state only if valid number plate is found
                if valid_number_plate_found:
                    file_data = {
                        'filename': file.name,
                        'extracted_text': final_output,
                    }
                    existing_files = [item['filename'] for item in st.session_state.number_plate_data]
                    if file.name not in existing_files:
                        st.session_state.number_plate_data.append(file_data)
                        save_row_to_excel(file_data)
                else:
                    file_data = {
                        'filename': file.name,
                        'extracted_text': "not found",
                    }
                    existing_files = [item['filename'] for item in st.session_state.number_plate_data]
                    if file.name not in existing_files:
                        st.session_state.number_plate_data.append(file_data)
                        save_row_to_excel(file_data)

                    
            else:
                # Save file temporarily and read with cv2.imread (same as test.py)
                # This ensures we use the exact same method as the isolated test
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
                    # Reset file pointer to beginning
                    file.seek(0)
                    # Save the uploaded file content to temporary file
                    tmp_file.write(file.read())
                    tmp_file_path = tmp_file.name
                
                try:
                    is_blank = detect_blank_image(tmp_file_path)
                finally:
                    # Clean up temporary file
                    if os.path.exists(tmp_file_path):
                        os.unlink(tmp_file_path)
                if is_blank:
                    final_output = 'Blank Image'
                else:
                    final_output = 'not found'                
                # # Store data in session state
                file_data = {
                'filename': file.name,
                'extracted_text': final_output,
                # 'coordinates': f"({x}, {y}, {width}, {height})" if coords else "No detection",
                # 'processing_timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                }

                existing_files = [item['filename'] for item in st.session_state.number_plate_data]
                if file.name not in existing_files:
                    st.session_state.number_plate_data.append(file_data)
                    save_row_to_excel(file_data)
                    
    if uploaded_file:
        st.image(uploaded_file, caption=uploaded_file.name, use_column_width=True)
        image = Image.open(uploaded_file)
        x, y, width, height = 0, 0, 0, 0
        number_plate_img, coords = yolo_predictions(image, net)
        valid_plate = None
        valid_text = None
        
        # Try each detected box in order
        for (x, y, width, height) in coords:
            # Crop and extract text
            cropped_np = crop_image(np.array(number_plate_img), x, y, width, height)
            extracted = extract_text(cropped_np)
            temp_text = " ".join(extracted)
            
            # Clean and normalize
            final = special_character_remover(temp_text)
            final = unnecessary_character_remover(final)
            final = normalize_plate_prefix(final)
            final = correct_indian_state_code(final)
            
            # Validate
            if is_indian_number_plate(final):
                valid_plate = (x, y, width, height)
                valid_text = final
                break   # stop at first valid plate
            
        # Display results
        if valid_plate:
            x, y, width, height = valid_plate
            cropped_np = crop_image(np.array(number_plate_img), x, y, width, height)
            st.image(cropped_np, caption="Detected Number Plate", use_column_width=True)
            st.markdown("<span style='color:green; font-weight:bold'>Valid Plate:</span>", unsafe_allow_html=True)
            st.write(valid_text)
        else:
            # If none valid, show first detection as a fallback
            if coords:
                x, y, width, height = coords[0]
                cropped_np = crop_image(np.array(number_plate_img), x, y, width, height)
                st.image(cropped_np, caption="Detected Number Plate (invalid)", use_column_width=True)
            st.markdown("<span style='color:red; font-weight:bold'>No valid number plate found.</span>", unsafe_allow_html=True)
            
            st.write(f"Detecting text from the image: {valid_text}")
            extracted_text = extract_text(number_plate_img)
            st.markdown("<span style='color:red; font-weight:bold'>Extracted text:</span>", unsafe_allow_html=True)
            temp_text = " ".join(extracted_text)
            # st.write(f"Original output {temp_text}")
            st.write(f"Original output: {temp_text}")
            final_output = special_character_remover(temp_text)
            final_output = unnecessary_character_remover(final_output)
            final_output = normalize_plate_prefix(final_output)
            final_output = correct_indian_state_code(final_output)
            st.write(f"Output after validation: {final_output}")
            
            
            if is_indian_number_plate(final_output):
                st.write(f"Number plate is valid: {final_output}")
            else:
                st.write(f"Number plate is not valid: {final_output}")
                
                #Enhancing image nd then processing it
                number_plate_img= enhance_plate_np(number_plate_img)
                st.image(number_plate_img, caption="Enhanced Number Plate", use_column_width=True)
                x, y, width, height = 0, 0, 0, 0
                number_plate_img, coords = yolo_predictions(number_plate_img, net)
                if coords:
                    x, y, width, height = coords[0]
                    cropped_image = crop_image(np.array(number_plate_img), x, y, width, height)
                    st.image(cropped_image, caption="Detected Number Plate", use_column_width=True)
                    extracted_text = extract_text(cropped_image)
                    st.write(f"Extracted text: {extracted_text}")
                else:
                    extracted_text = extract_text(number_plate_img)
                    temp_text = " ".join(extracted_text)
                    final_output = special_character_remover(temp_text)
                    final_output = unnecessary_character_remover(final_output)
                    final_output = normalize_plate_prefix(final_output)
                    final_output = correct_indian_state_code(final_output)
                    st.write(f"Program failed to detect the number plate: {final_output}")
                    
                
            # Store data in session state
            file_data = {
            'filename': uploaded_file.name,
            'extracted_text': final_output,
            # 'coordinates': f"({x}, {y}, {width}, {height})" if coords else "No detection",
            # 'processing_timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            existing_files = [item['filename'] for item in st.session_state.number_plate_data]
            if uploaded_file.name not in existing_files:
                st.session_state.number_plate_data.append(file_data)
        
                  
    # Display collected data
    if st.session_state.number_plate_data:
        st.subheader("Processed Number Plates")
        df = pd.DataFrame(st.session_state.number_plate_data)
        st.dataframe(df)

        # Export to Excel functionality
        @st.cache_data
        def convert_df_to_excel(dataframe):
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                dataframe.to_excel(writer, index=False, sheet_name='NumberPlateData')
            processed_data = output.getvalue()
            return processed_data

        excel_data = convert_df_to_excel(df)

        # Download button for Excel file
        st.download_button(
            label="Download Excel File",
            data=excel_data,
            file_name='number_plate_data.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )

        # Option to clear all data
        if st.button("Clear All Data"):
            st.session_state.number_plate_data = []
            st.success("All data cleared!")
            st.rerun()

if __name__ == "__main__":
    main()
