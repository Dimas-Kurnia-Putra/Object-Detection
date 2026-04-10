from ultralytics import YOLO
import cv2
from collections import Counter

# Load model YOLOv8s (small)
model = YOLO("yolov8s.pt")

# Buka webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # lebar
cap.set(4, 480)  # tinggi

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi objek
    results = model.predict(source=frame, conf=0.4, verbose=False)
    boxes = results[0].boxes
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()

    # Hitung objek
    object_counter = Counter()

    # Gambar bounding box + label
    for i, box in enumerate(boxes.xyxy):
        x1, y1, x2, y2 = map(int, box)
        class_id = class_ids[i]
        conf = confs[i]
        class_name = model.names[class_id]
        label = f"{class_name} {conf:.2f}"

        # Kotak deteksi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        # Teks label
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Tambah ke counter
        object_counter[class_name] += 1

    # Kalau ada bottle, munculkan ALERT di frame
    if "bottle" in object_counter:
        cv2.putText(frame, "ALERT: BOTOL TERDETEKSI", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # Tampilkan hasil deteksi
    cv2.imshow("YOLOv8 Real-Time Detection", frame)

    # Print ke terminal
    if object_counter:
        print("🔍 Deteksi Objek:", ", ".join(f"{obj}: {count}" for obj, count in object_counter.items()))

    # Tombol 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
