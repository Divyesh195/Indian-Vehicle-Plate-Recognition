import numpy as np
from ocr_module import extract_text
from PIL import Image

image = Image.open("Number_plate_folder/IMG_20240213_130141.jpg")
extracted_text = extract_text(np.array(image.convert("RGB")))
print(extracted_text)