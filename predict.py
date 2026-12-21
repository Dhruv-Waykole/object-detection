from ultralytics import YOLO
from pathlib import Path
from PIL import Image, ImageTk
from time import perf_counter

import tkinter as tk
import torch
import cv2


# Project directory
ROOT = Path(__file__).resolve().parent

# Load trained model
MODEL_PATH = ROOT / "runs" / "trails" / "weights" / "best.pt"

model = YOLO(str(MODEL_PATH))

# Select hardware
device = 0 if torch.cuda.is_available() else "cpu"

print("Model loaded successfully!")
print("Classes:", model.names)
print("Device:", device)


# Select input image or video
SOURCE = ROOT / "test3.jpg"

# Create output folder
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Detection settings
CONFIDENCE = 0.4
IMAGE_SIZE = 640


# Create display window
window = tk.Tk()
window.title("Road Hazard Detection - YOLO26n")
window.configure(bg="black")

display = tk.Label(window, bg="black")
display.pack()


# Initialize variables
cap = None
writer = None

previous_time = None
fps = 0


# Display processed frame
def show_frame(frame):

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(rgb_frame)

    image.thumbnail((1280, 720))

    photo = ImageTk.PhotoImage(image)

    display.configure(image=photo)

    display.image = photo


# Perform object detection
def detect_objects(frame):

    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        device=device,
        verbose=False
    )

    annotated_frame = frame.copy()

    for box in results[0].boxes:

        # Get bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Get class and confidence
        class_id = int(box.cls.item())

        confidence = box.conf.item()

        class_name = model.names[class_id]

        # Create label
        label = f"{class_name} {confidence:.2%}"

        # Draw red bounding box
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        # Calculate label size
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )

        label_y = max(y1, text_height + baseline + 10)

        # Draw red label background
        cv2.rectangle(
            annotated_frame,
            (x1, label_y - text_height - baseline - 10),
            (x1 + text_width + 10, label_y),
            (0, 0, 255),
            -1
        )

        # Draw white class name
        cv2.putText(
            annotated_frame,
            label,
            (x1 + 5, label_y - baseline - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    return annotated_frame


# Close window and save video
def close_window(event=None):

    if cap is not None:
        cap.release()

    if writer is not None:
        writer.release()

    window.destroy()


# Keyboard controls
window.bind("<q>", close_window)
window.bind("<Q>", close_window)
window.bind("<Escape>", close_window)

window.protocol("WM_DELETE_WINDOW", close_window)


# Process video
def process_video():

    global previous_time, fps

    success, frame = cap.read()

    if not success:

        cap.release()
        writer.release()

        print("Video processing completed!")
        print("Video saved at:", output_path)

        return

    # Detect objects
    annotated_frame = detect_objects(frame)

    # Calculate FPS
    current_time = perf_counter()

    if previous_time is not None:

        elapsed_time = current_time - previous_time

        current_fps = 1 / max(elapsed_time, 0.000001)

        if fps == 0:
            fps = current_fps

        else:
            fps = (0.9 * fps) + (0.1 * current_fps)

    previous_time = current_time

    # Draw FPS background
    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (240, 60),
        (0, 0, 0),
        -1
    )

    # Draw FPS counter
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Save annotated video frame
    writer.write(annotated_frame)

    # Display annotated video frame
    show_frame(annotated_frame)

    window.after(1, process_video)


# Process image
def process_image():

    frame = cv2.imread(str(SOURCE))

    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {SOURCE}")

    start_time = perf_counter()

    annotated_frame = detect_objects(frame)

    end_time = perf_counter()

    processing_time = (end_time - start_time) * 1000

    # Display processing time
    cv2.putText(
        annotated_frame,
        f"Time: {processing_time:.1f} ms",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Create output image path
    output_path = OUTPUT_DIR / f"{SOURCE.stem}_detected.jpg"

    # Save annotated image
    if not cv2.imwrite(str(output_path), annotated_frame):
        raise IOError("Could not save annotated image")

    print("Image saved at:", output_path)

    # Display annotated image
    show_frame(annotated_frame)


# Check whether input is an image or video
if SOURCE.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:

    process_image()

else:

    # Open video
    cap = cv2.VideoCapture(str(SOURCE))

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {SOURCE}")

    # Get original video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if not 0 < video_fps < 1000:
        video_fps = 30

    # Create output video path
    output_path = OUTPUT_DIR / f"{SOURCE.stem}_detected.mp4"

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        video_fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video")

    process_video()


# Keep display window open
window.mainloop()