import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLO model
model = YOLO("yolo11n.pt")

# Initialize DeepSORT
tracker = DeepSort(
    max_age=10,
    n_init=3
)

# IP Webcam URL
url = "http://100.80.166.172:8080/video"

cap = cv2.VideoCapture(url)

# Vehicle classes
vehicle_classes = [
    'car',
    'truck',
    'bus',
    'motorcycle',
    'bicycle'
]
# Store analytics data
vehicle_counts = []
frame_numbers = []
frame_id = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO Detection
    results = model(frame, conf=0.5)

    detections = []

    for r in results:

        boxes = r.boxes

        for box in boxes:

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            confidence = float(box.conf[0])

            # Only detect vehicles
            if class_name in vehicle_classes:

                x1, y1, x2, y2 = box.xyxy[0]

                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)

                width = x2 - x1
                height = y2 - y1
                # Ignore very small boxes
                if width < 40 or height < 40:
                 continue

                detections.append((
                    [x1, y1, width, height],
                    confidence,
                    class_name
                ))

    # DeepSORT Tracking
    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )

    vehicle_count = 0

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = track.track_id

        ltrb = track.to_ltrb()

        x1, y1, x2, y2 = map(int, ltrb)

        vehicle_count += 1

        # Draw tracking box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Show tracking ID
        cv2.putText(
            frame,
            f"ID: {track_id}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Store analytics data
    vehicle_counts.append(vehicle_count)

    frame_numbers.append(frame_id)

    frame_id += 1

    # Traffic Status Logic
    if vehicle_count <= 5:
        traffic_status = "LOW"
        color = (0, 255, 0)

    elif vehicle_count <= 15:
        traffic_status = "MEDIUM"
        color = (0, 255, 255)

    else:
        traffic_status = "HIGH"
        color = (0, 0, 255)

    # Show Vehicle Count
    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        3
    )

    # Show Traffic Status
    cv2.putText(
        frame,
        f"Traffic: {traffic_status}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        3
    )

    # Display Output
    cv2.imshow("Live Traffic Monitoring", frame)

    # Press q to quit
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Print Stored Data
print("Frame Numbers:", frame_numbers)

print("Vehicle Counts:", vehicle_counts)