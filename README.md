#  Road Lane Detection using OpenCV

A simple **computer vision project** that detects road lane lines in **images and videos** using **OpenCV**, **Canny Edge Detection**, and the **Hough Line Transform**.

---

##  How It Works
1. Convert frame to **grayscale**
2. Apply **Canny edge detection**
3. Mask the **region of interest (ROI)**
4. Detect straight lines using **Hough Transform**
5. Overlay detected lanes on the original image/video

---

##  Requirements
Install dependencies:
```bash
pip install opencv-python numpy matplotlib
