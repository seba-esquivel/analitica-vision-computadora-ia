import os
import time
import sqlite3
from datetime import datetime
import cv2
from ultralytics import YOLO

DB_PATH = "events.db"
ASSETS_DIR = "assets"
MAX_CAPACITY = 2
ALERT_COOLDOWN_SEC = 10


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS capacity_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            person_count INTEGER NOT NULL,
            max_allowed INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def run_vision_monitor(camera_index: int = 0) -> None:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    conn = init_db(DB_PATH)
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("No se pudo acceder a la camara local.")

    last_alert_time = 0.0
    prev_frame_time = time.time()

    print("Monitor activo. Presiona 's' para guardar captura en assets/ o 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        person_count = 0

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            if conf < 0.45:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            is_person = cls_id == 0
            if is_person:
                person_count += 1

            color = (0, 200, 100) if is_person else (255, 160, 50)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        now = time.time()
        fps = 1.0 / max(now - prev_frame_time, 1e-5)
        prev_frame_time = now

        alert_active = person_count > MAX_CAPACITY
        if alert_active and (now - last_alert_time > ALERT_COOLDOWN_SEC):
            conn.execute(
                "INSERT INTO capacity_alerts (timestamp, person_count, max_allowed) VALUES (?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), person_count, MAX_CAPACITY),
            )
            conn.commit()
            last_alert_time = now

        banner_color = (0, 0, 210) if alert_active else (30, 30, 30)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), banner_color, -1)
        status_txt = f"Personas: {person_count}/{MAX_CAPACITY} | FPS: {fps:.1f}"
        if alert_active:
            status_txt += " | ALERTA: AFORO EXCEDIDO"
        cv2.putText(frame, status_txt, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Real-Time Vision Analytics (YOLOv8 + OpenCV)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            snap_path = os.path.join(ASSETS_DIR, "demo_capture.png")
            cv2.imwrite(snap_path, frame)
            print(f"Captura guardada en {snap_path}")
        elif key == ord("q"):
            break

    cap.release()
    conn.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_vision_monitor()
