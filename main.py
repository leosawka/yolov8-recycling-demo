import cv2
from ultralytics import YOLO
from collections import defaultdict
import os
import time

MAX_RETRIES = 3
RETRY_DELAY = 2

recyclable_classes = {"bottle", "cup", "can", "fork", "knife", "spoon", "box", "paper"}
class_names = YOLO("yolov8n.pt").model.names

def clean_exit():
    print("\nClosing program...")
    cv2.destroyAllWindows()
    os._exit(0)

def run_detection():
    print("Starting detection with tracking...")
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("The camera could not be opened.")
        return False

    counts = defaultdict(int)
    already_counted_ids = set()

    while True:
        ret, frame = cap.read()
        key = cv2.waitKey(1)

        if key == ord('r'):
            print("Rebooting...")
            cap.release()
            return False

        if not ret:
            print("Could not capture frame. Rebooting...")
            cap.release()
            return False

        results = model.track(source=frame, persist=True, verbose=False)
        annotated_frame = results[0].plot()

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0]) if box.conf is not None else 1.0
            label = class_names[cls_id]

            if conf < 0.5:
                label = 'unknown'

            if label not in recyclable_classes and label != "unknown":
                continue

            track_id = int(box.id[0]) if box.id is not None else None

            if track_id is not None and track_id not in already_counted_ids:
                counts[label] += 1
                already_counted_ids.add(track_id)

        y_offset = 30
        for label, total in counts.items():
            cv2.putText(
                annotated_frame,
                f"{label}: {total}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )
            y_offset += 30

        cv2.imshow("Recycling with tracking (YOLOv8)", annotated_frame)

        if key == ord('q') or key == 27:
            cap.release()
            clean_exit()

def main():
    attempts = 0
    while attempts < MAX_RETRIES:
        success = run_detection()
        if success is not False:
            break
        attempts += 1
        print(f"Retry {attempts}/{MAX_RETRIES} in {RETRY_DELAY} seconds...")
        time.sleep(RETRY_DELAY)

    print("Retries have been exhausted.")
    clean_exit()

if __name__ == "__main__":
    print("Press 'q' or 'Escape' to exit.\n")
    main()
