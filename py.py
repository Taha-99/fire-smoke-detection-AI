from ultralytics import YOLO

if __name__ == '__main__':
    # Load the model
    model = YOLO("yolov8m.pt")

    # Train the model
    model.train(
        data="data.yaml",
        epochs=(60),
        imgsz=416,
        batch=8,
        optimizer="Adam",
        lr0=0.001,
        box=8.0,
        cls=1.0,
        dfl=2.0,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        patience=20,
        amp=True,
        cache=False,
        device=0,
        workers=4,
        name="fire_smoke_person_detector"
    )