# AI-Based Driver Drowsiness Detection System

## Overview
A real-time computer vision system designed to prevent road accidents by detecting early signs of driver fatigue. The system monitors facial landmarks via a live webcam feed, calculates eye closure and yawning metrics, triggers immediate audio-visual alerts, and logs event data into a **Power BI** dashboard for safety analytics.

## Tech Stack
- **Programming Language:** Python
- **Computer Vision & Deep Learning:** OpenCV, dlib / MediaPipe, TensorFlow / Keras (CNN)
- **Data Analysis & Visualization:** Power BI, Pandas, NumPy, Excel / CSV logging

## How It Works
1. **Face & Landmark Detection:** Captures real-time video frames using OpenCV and maps key facial landmarks around the eyes and mouth.
2. **Fatigue Metric Calculation:**
   - **Eye Aspect Ratio (EAR):** Tracks eye closure duration to detect micro-sleeps and prolonged blinking.
   - **Mouth Aspect Ratio (MAR):** Identifies frequent yawning as an early indicator of drowsiness.
3. **Classification & Alerting:** Uses threshold logic and a Convolutional Neural Network (CNN) classifier to verify eye states and trigger an immediate alarm when drowsiness exceeds safe limits.
4. **Power BI Analytics Integration:** Logs alert timestamps, drowsiness frequency, and session metrics to a structured dataset visualized in Power BI to track high-risk time windows and driver fatigue trends.

## Key Features
- Real-time webcam detection with low latency
- Dual-metric monitoring (EAR for eye closure + MAR for yawning)
- Automated audio alert system for instant driver intervention
- Interactive Power BI reporting dashboard for post-trip fatigue analysis

## How to Run Locally
```bash
# 1. Clone the repository
git clone [https://github.com/Dhiviyadharsan/driver_drowsiness_detection.git](https://github.com/Dhiviyadharsan/driver_drowsiness_detection.git)
cd driver_drowsiness_detection

# 2. Install required dependencies
pip install -r requirements.txt

# 3. Run the detection script
python main.py
