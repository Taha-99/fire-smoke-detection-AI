from ultralytics import YOLO
import cv2

# Load the YOLOv8 model (pre-trained or fine-tuned)
model = YOLO("./runs/detect/fire_smoke_person_detector7/weights/best.pt",)

# Path to your test image
image_path = "C:/Users/InnoVibe/Desktop/fire.webp"  # Replace with the actual path to your image

# Perform inference on the image
results = model.predict(source=image_path, save=True, imgsz=640)

# Display the annotated image
for result in results:
    # Convert the annotated image to a NumPy array for OpenCV compatibility
    annotated_image = result.plot()

    # Display the annotated image
    cv2.imshow("YOLOv8 Inference", annotated_image)

    # Wait for a key press before closing the window
    cv2.waitKey(0)  # Waits indefinitely until a key is pressed

    # Close all OpenCV windows
    cv2.destroyAllWindows()