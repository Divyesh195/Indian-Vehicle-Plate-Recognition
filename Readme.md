# Number Plate Recognition

Streamlit app (`HF/final.py`) that detects Indian vehicle number plates and reads the text.

## Flow

1. **Detect** — YOLOv8 ONNX model (`best.onnx`) via OpenCV DNN finds plate bounding boxes (NMS filters overlaps).
2. **Crop & read** — Cropped plate goes through OCR:
   - **TrOCR** (full plate) first
   - If text is under 8 chars → split plate horizontally and run TrOCR on each half (stacked plates)
   - Still weak → **EasyOCR** detects regions, TrOCR reads each crop
3. **Correct** — Clean and fix OCR mistakes against Indian plate rules, then save results to Excel.

## Tech

| Piece | Tool |
|--------|------|
| UI | Streamlit |
| Detection | OpenCV + YOLO ONNX |
| OCR | Hugging Face TrOCR, EasyOCR |
| Correction | Regex + rule-based fixes |

## Post-extraction correction

Raw OCR text is noisy. Pipeline (in order):

1. Strip non-alphanumeric characters  
2. Gujarat-specific fixes (`GI`→`GJ`, `GJO`→`GJ0`, etc.)  
3. Trim junk prefix / excess trailing digits  
4. **Position-aware OCR swaps** — e.g. `O↔0`, `I↔1`, `S↔5`, `B↔8` based on expected letter vs digit slots (`XX##YY####`)  
5. Fix invalid state codes via known confusions + similarity match  
6. If **BH series** (`##BH…`), coerce trailing series letters the same way  

Result is validated against standard / Bharat plate patterns before being kept.
