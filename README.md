# CV_PR3: Integrated Computer Vision Pipeline (OpenCV 5.0 + YuNet + YOLOv8)

**Institute:** Red & White Skill Education  
**Subject:** Deep Learning — PR 2 (Total Marks: 10)  

---

## 📌 Project Overview
This project integrates **classical image processing** with modern **deep-learning-based detection** inside the OpenCV 5.0 ecosystem. It simulates a low-cost smart surveillance / retail analytics edge-deployment system where lightweight classical algorithms (morphology, bitwise filtering, histograms) pre-clean the video stream before high-performance neural networks (YuNet face detection + YOLOv8 object detection) perform identification.

---

## 📂 Data & Model Sources
- **Static Image Pack:** OpenCV sample dataset (`lena.jpg`, `messi5.jpg`, `stuff.jpg`, `box.png`, etc.) supplemented with test images.
- **Face Detector Weights:** `face_detection_yunet_2023mar.onnx` (OpenCV Zoo / OpenCV 5.0 bundled YuNet).
- **Object Detector Weights:** `yolov8n.pt` (Ultralytics YOLOv8 Nano, pretrained on COCO 80 classes).
- **Live Stream:** Laptop webcam (`cv2.VideoCapture(0)`) or pre-recorded video substitution.

---

## 🛠️ Installation & Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/omvaja693-create/cv-pr3-yunet-yolov8-pipeline.git
   cd cv-pr3-yunet-yolov8-pipeline
   ```
   
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure required files are placed correctly:
   - Images in `data/images/`
   - Model weights in `data/models/`

---

## 📋 5 Topics & Task Breakdown

### 1. Morphological Operations
*Erosion, dilation, opening, closing, and structural kernel shape/size analysis.*  
- **Theory:** Erosion acts as a local minimum filter (removes bright noise); dilation acts as a local maximum filter (fills dark gaps). Opening ($erosion \rightarrow dilation$) removes salt-and-pepper noise while preserving overall shape geometry.  
- **Visual (`plots/morphology_grid.png`):**  
  ![Morphology Grid](plots/morphology_grid.png)

---

### 2. Bitwise Operations & Image Histograms
*Bitwise logic (AND, OR, XOR, NOT), masked region overlays, colour histograms, and brightness/contrast tuning.*  
- **Theory:** Intensity transformation formula $g(x) = \alpha \cdot f(x) + \beta$ where $\alpha$ controls contrast gain and $\beta$ controls brightness offset. Histograms diagnose exposure before detector ingestion.  
- **Visual (`plots/histogram_comparison.png`):**  
  ![Histogram Comparison](plots/histogram_comparison.png)

---

### 3. Face Detection with YuNet (OpenCV 5.0)
*Modern CNN-based face detection (`cv2.FaceDetectorYN`), 5 facial landmarks, score thresholds, and privacy blur.*  
- **Theory:** YuNet predicts bounding boxes, confidence scores, and 5 facial landmarks (eyes, nose, mouth corners) in a single forward pass. Score thresholding trades off false positives against missed detections.  
- **Visual (`plots/face_detection_comparison.png`):**  
  ![Face Detection](plots/face_detection_comparison.png)

---

### 4. Object Detection with YOLOv8
*Single-stage grid-based object detection (`YOLO('yolov8n.pt')`), confidence/IoU threshold tuning, and per-class summary.*  
- **Theory:** YOLO divides the image into a grid, directly regressing bounding boxes and class probabilities in one pass, followed by Non-Max Suppression (NMS) to eliminate duplicate boxes.  
- **Visual (`plots/yolo_detections.png`):**  
  ![YOLO Detections](plots/yolo_detections.png)

---

### 5. Integrated Pipeline & FPS Benchmarking
*Unified stream combining YuNet face boxes (green) and YOLO object boxes (red), morphological pre-cleaning, and FPS benchmarking.*  
- **Visual (`plots/fps_comparison.png`):**  
  ![FPS Comparison](plots/fps_comparison.png)

---

## 📊 Results Comparison Table

| Technique | Type | What It Detects | Lighting Robustness | Approx. FPS | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Morphology** | Classical | Structural binary noise & shapes | Moderate | 120+ | Mask pre-cleaning |
| **Bitwise / Hist** | Classical | Masked regions & exposure stats | High | 95+ | ROI extraction & diagnostics |
| **YuNet Face** | Deep Learning | Faces & 5 facial landmarks | High | 45 | Surveillance & privacy anonymisation |
| **YOLOv8n** | Deep Learning | 80 COCO object classes | High | 35 | Smart retail & multi-object tracking |
| **Integrated** | Combined DL + Classical | Faces + COCO Objects | High | 28 | Full security monitoring dashboard |

*Results Summary Matrix (`plots/results_table.png`):*  
![Results Table](plots/results_table.png)

---

## 🎥 Explanatory Video Link
- **Video Title:** `CV_PR3_YourName_GRID.mp4`
- **Link:** [Google Drive / YouTube Link Here] *(Placeholder to be updated with your recorded video)*

---

## 🛠️ Tools & Technologies
- Python 3.13 / OpenCV 5.0 (`opencv-contrib-python`)
- Ultralytics YOLOv8
- NumPy & Matplotlib
- Jupyter Notebook

---
Built for Deep Learning PR 2 submission at Red & White Skill Education.
