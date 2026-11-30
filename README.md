# Vehicle Speed Detection System V4

## Project Description
ระบบตรวจจับและประมาณความเร็วของรถยนต์จากวิดีโอ
โดยใช้ YOLO26 ร่วมกับ ByteTrack และ OpenCV
แสดงผลผ่านเว็บไซต์ Streamlit Dashboard

## Technologies
- Python 3.11
- YOLO26
- ByteTrack
- OpenCV
- Streamlit
- Pandas
- Plotly

## Features
- Upload traffic video
- Vehicle detection and tracking
- Vehicle speed estimation
- Adjustable measurement lines
- Adjustable speed limit and distance
- Normal and overspeed classification
- Traffic statistics and visualization
- Download CSV report
- Download processed video

## Installation
pip install -r requirements.txt

## Run Application
python -m streamlit run app_v4.py

## Website
http://localhost:8501

## How to Use
1. Upload traffic.mp4 or another traffic video.
2. Set the speed limit.
3. Set the distance between measurement lines.
4. Adjust Line A and Line B.
5. Click Start Detection.
6. View detection results and statistics.
7. Download CSV report and processed video.

## Limitations
The calculated speeds are estimates.
Real-world distance calibration is required.
The system is a prototype and is not intended
for official traffic law enforcement.
