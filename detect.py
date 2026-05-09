from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Read image
img = cv2.imread("person.jpg")

# Detect objects
results = model(img)

# Show result
annotated_frame = results[0].plot()

cv2.imshow("Detection", annotated_frame)

cv2.waitKey(0)
cv2.destroyAllWindows()