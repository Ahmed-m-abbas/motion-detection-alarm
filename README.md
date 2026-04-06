# Motion Detection Alarm System using Python & OpenCV

Detect motion in video by comparing frames against an adaptive background model. Highlights moving regions with bounding boxes and contour outlines.

## How it works
1. First frame becomes the reference background
2. Each new frame is compared against the reference using absolute difference
3. Difference image is thresholded and dilated to find motion regions
4. Contours are extracted and filtered by minimum area
5. Bounding boxes and contour outlines are drawn on detected motion
6. Background adapts slowly over time using weighted averaging

## Run
```bash
python3 motion_detect.py
```

Place your video as `input.mp4` in the same folder.

## Tech
- Python
- OpenCV
- NumPy
