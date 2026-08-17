import streamlit as st
from PIL import Image
import onnx
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import plotly.express as px
import matplotlib.pyplot as plt
import xml.etree.ElementTree as xet
import pytesseract
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import easyocr
import re
import time

from glob import glob
from skimage import io
from sklearn.cluster import DBSCAN
from scipy.signal import find_peaks
from shutil import copy
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import TensorBoard
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

pytesseract.pytesseract.tesseract_cmd = r'C:\Users\Divyesh Parmar\Downloads\Tesserect OCR\tesseract.exe'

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

#Function to check stacked plate, rerun True if stacked plate else False
    
def enhance_number_plate(image_path_or_array, method='comprehensive'):
    """
    Enhance number plate image for better OCR results.
    
    Args:
        image_path_or_array: Path to image file or numpy array
        method: 'comprehensive', 'deblur', 'contrast', 'sharpen', 'adaptive'
    
    Returns:
        Enhanced image as numpy array
    """
    # Load image
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
    else:
        img = image_path_or_array.copy()
    
    if method == 'comprehensive':
        return comprehensive_enhancement(img)
    elif method == 'deblur':
        return deblur_image(img)
    elif method == 'contrast':
        return enhance_contrast(img)
    elif method == 'sharpen':
        return sharpen_image(img)
    elif method == 'adaptive':
        return adaptive_enhancement(img)
    else:
        return comprehensive_enhancement(img)

def comprehensive_enhancement(img):
    """Apply multiple enhancement techniques"""
    # 1. Resize for better processing (if too small)
    h, w = img.shape[:2]
    if w < 200:
        scale = 200 / w
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # 3. Noise reduction
    denoised = cv2.fastNlMeansDenoising(gray)
    
    # 4. Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(denoised)
    
    # 5. Sharpening kernel
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    # 6. Gaussian blur to smooth and then sharpen
    blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)
    final = cv2.addWeighted(sharpened, 1.5, blurred, -0.5, 0)
    
    return final

def deblur_image(img):
    """Specific deblurring technique for motion blur"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Create a motion blur kernel (adjust angle and size based on blur direction)
    kernel_size = 15
    kernel_motion_blur = np.zeros((kernel_size, kernel_size))
    kernel_motion_blur[int((kernel_size-1)/2), :] = np.ones(kernel_size)
    kernel_motion_blur = kernel_motion_blur / kernel_size
    
    # Apply Wiener filter approximation
    # First, apply the inverse of motion blur
    deblurred = cv2.filter2D(gray, -1, kernel_motion_blur)
    
    # Sharpen
    kernel_sharpen = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
    sharpened = cv2.filter2D(deblurred, -1, kernel_sharpen)
    
    return sharpened

def enhance_contrast(img):
    """Enhance contrast and brightness"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Apply histogram equalization
    equalized = cv2.equalizeHist(gray)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe.apply(gray)
    
    # Combine both
    enhanced = cv2.addWeighted(equalized, 0.5, cl1, 0.5, 0)
    
    return enhanced

def sharpen_image(img):
    """Apply various sharpening techniques"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Unsharp masking
    gaussian = cv2.GaussianBlur(gray, (9, 9), 10.0)
    unsharp_image = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0, gray)
    
    # Additional sharpening kernel
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(unsharp_image, -1, kernel)
    
    return sharpened

def adaptive_enhancement(img):
    """Adaptive enhancement based on image statistics"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Calculate image statistics
    mean_val = np.mean(gray)
    std_val = np.std(gray)
    
    # Adaptive contrast enhancement
    if std_val < 30:  # Low contrast
        alpha = 2.0  # Increase contrast more
        beta = -mean_val * 0.5  # Adjust brightness
    else:
        alpha = 1.5
        beta = -mean_val * 0.2
    
    enhanced = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
    
    # Apply adaptive thresholding for very poor quality images
    if mean_val < 100:  # Dark image
        enhanced = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
    
    return enhanced

def morphological_enhancement(img):
    """Use morphological operations to clean up the image"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Apply morphological opening to remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opening = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Apply morphological closing to fill gaps
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    return closing

#Function to remove any special characters
def clean_number_plate(raw_output):

    if not raw_output:
        return ""
    
    # Keep only alphanumeric characters and spaces
    cleaned = ''.join(char for char in raw_output if char.isalnum() or char.isspace())
    
    # Normalize whitespace
    cleaned = ' '.join(cleaned.split())
    return cleaned.strip()
   
#Function to clear unnecessary elements
def strip_and_process(s: str) -> str:
 
    if s is None:
        return ""
    
    # Remove leading whitespace
    s_stripped = s.lstrip()
    if len(s_stripped) < 3:
        return s_stripped

    # Extract the first three characters
    first_three = s_stripped[:3]

    # Check if all three are digits or all three are letters
    if first_three.isdigit() or first_three.isalpha():
        # Remove the first character and return the rest
        return s_stripped[1:]
    else:
        return s_stripped 

def main():
    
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
        
    st.title("Automatic Number Plate Recognition (ANPR) App")
    st.write("Upload an image and let the app detect the vehicle number plate.")

    uploaded_image = st.file_uploader("Choose an image ", type=["jpg", "jpeg", "png"])

    if uploaded_image is not None:
        # Display the uploaded image
        st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)

        # Convert the uploaded image to a PIL Image
        image = Image.open(uploaded_image)
        
        #Initialize cords 
        x, y, width, height = 0, 0, 0, 0

        # Detect the number plate
        number_plate_img, coords = yolo_predictions(image, net)
        
        if coords:  
            #Most probably first box will be the number plate
            x, y, width, height = coords[0]
            cropped_image = crop_image(np.array(number_plate_img), x, y, width, height)
            st.image(cropped_image, caption="Detected Number Plate", use_column_width=True)
            extracted_text = extract_text(cropped_image)
        else:
            extracted_text = extract_text(number_plate_img)
        
        st.markdown("<span style='color:red; font-weight:bold'>Extracted text:</span>", unsafe_allow_html=True)
        temp_text = " ".join(extracted_text)
        # st.write(f"Original output {temp_text}")
        final_output = clean_number_plate(temp_text)
        final_output = strip_and_process(final_output)
        st.write(f"{final_output}")


if __name__ == "__main__":
    main()
