import cv2
import numpy as np
import time

# Open video file
video = cv2.VideoCapture("input.mp4")

# Get video properties
fps = int(video.get(cv2.CAP_PROP_FPS))
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video writer
output = cv2.VideoWriter(
    "output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
)

# Motion detection parameters
MIN_CONTOUR_AREA = 1500     # minimum area to count as motion
BLUR_KERNEL = (15, 15)      # Gaussian blur size
THRESHOLD_VALUE = 25        # difference threshold
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

# Read first frame as reference background
ret, first_frame = video.read()
if not ret:
    print("Error: Could not read video")
    exit()

# Convert reference to grayscale and blur
ref_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
ref_gray = cv2.GaussianBlur(ref_gray, BLUR_KERNEL, 0)

frame_count = 0
motion_frames = 0
last_alarm_time = 0
alarm_active = False

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame_count += 1

    # Convert current frame to grayscale and blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    # Compute absolute difference from reference
    delta = cv2.absdiff(ref_gray, gray)

    # Threshold the difference
    thresh = cv2.threshold(delta, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)[1]

    # Morphological close to merge nearby regions, then dilate
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=2)
    thresh = cv2.dilate(thresh, MORPH_KERNEL, iterations=3)

    # Find contours of moving regions
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    motion_detected = False
    total_motion_area = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CONTOUR_AREA:
            continue

        motion_detected = True
        total_motion_area += area

        # Draw bounding box with padding around motion
        x, y, w, h = cv2.boundingRect(contour)
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(width, x + w + pad)
        y2 = min(height, y + h + pad)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

        # Draw contour outline
        cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

    # Calculate motion percentage
    motion_pct = (total_motion_area / (width * height)) * 100

    # Status display
    if motion_detected:
        motion_frames += 1
        status = "MOTION DETECTED"
        status_color = (0, 0, 255)
        alarm_active = True

        # Alarm indicator
        cv2.rectangle(frame, (0, 0), (width, 8), (0, 0, 255), -1)
        cv2.rectangle(frame, (0, height - 8), (width, height), (0, 0, 255), -1)
    else:
        status = "Monitoring..."
        status_color = (0, 255, 0)
        alarm_active = False

    # Draw status bar background
    cv2.rectangle(frame, (0, 0), (width, 80), (0, 0, 0), -1)

    # Status text
    cv2.putText(
        frame, status, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2,
    )

    # Motion area info
    cv2.putText(
        frame, f"Motion area: {motion_pct:.1f}%", (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2,
    )

    # Frame counter
    cv2.putText(
        frame, f"Frame: {frame_count}", (width - 180, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
    )

    # Motion frames counter
    cv2.putText(
        frame, f"Alerts: {motion_frames}", (width - 180, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1,
    )

    # Write frame to output
    output.write(frame)
    flag = " *** ALARM ***" if motion_detected else ""
    print(f"Frame {frame_count} - Motion: {motion_pct:.1f}%{flag}")

    # Update reference frame slowly (adaptive background)
    ref_gray = cv2.addWeighted(ref_gray, 0.97, gray, 0.03, 0)

video.release()
output.release()
print(f"\nDone! Processed {frame_count} frames")
print(f"Motion detected in {motion_frames} frames")
print("Output saved to: output.mp4")
