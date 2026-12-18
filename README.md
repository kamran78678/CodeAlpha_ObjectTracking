# Object Detection and Tracking

Part of the CodeAlpha AI Internship (Task 4).

- Detection: YOLOv8 (pre-trained on COCO, 80 classes)
- Tracking: Deep SORT (persistent ID per object)
- Input: webcam or video file (OpenCV)

## Run it
```bash
pip install -r requirements.txt
python track.py                          # webcam
python track.py --source video.mp4       # video file
python track.py --source video.mp4 --save output.mp4
```
Press `q` to quit.
