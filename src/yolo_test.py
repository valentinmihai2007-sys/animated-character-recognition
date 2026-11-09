from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # load a pretrained YOLOv8n model
results = model(r"C:\Users\Mihai\Downloads\MV5BYTU2NWZlZDItMjNhOS00NTg5LTk3ZWMtOTQxY2Y4ZWMyMjYwXkEyXkFqcGc@._V1_.jpg", conf=0.5)  # predict on an image
for result in results:
    boxes = result.boxes

    print("Number of detections:", len(boxes))

    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

        class_name = result.names[class_id]  # Get class name from the model's names
        print(
            f"{class_name} "
            f"{confidence:.2f} "
            f"box={coordinates}"
        )