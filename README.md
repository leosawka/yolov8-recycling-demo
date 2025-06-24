# reciclaje-demo

A real-time object detection and tracking application using YOLOv8, focused on identifying and counting recyclable items such as bottles, cups, paper, and more from a webcam feed.

## Features

- Detects recyclable objects using YOLOv8 (`yolov8n.pt`)
- Tracks objects to avoid double-counting
- Displays real-time annotations and class-specific counters
- Supports live camera input
- Graceful exit and retry on failure
- Reboot hotkey (press `r`)

## Requirements

- Python 3.8+
- OpenCV
- Ultralytics (YOLOv8)

## Installation

```bash
pip install opencv-python ultralytics
pip install opencv-python ultralytics
```
## Usage
To run the program:
```
python main.py
```

## Controls

* Press `'q'` or `'Escape'` to quit

* Press `'r'` to restart detection loop

## Notes

* The `yolov8n.pt` model file is required but not included in this repository.

* Only recyclable materials are counted, such as bottle, cup, can, paper, etc.

## Future Plans

* Train a custom model to improve detection of wrinkled or colored paper types

* Export detection statistics to CSV or JSON

* Add a graphical interface for camera selection and visualization

## License
```
MIT License
```
