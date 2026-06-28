from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Train
model.train(

    data="dataset/data.yaml",

    epochs=50,

    imgsz=640,

    batch=8,

    device="cpu"

)