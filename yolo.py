from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train2/weights/best.pt")

img = cv2.imread("test.jpg")   # use your image
results = model(img)

results[0].show()