from flask import Flask, render_template, request
import cv2, os, math, cvzone
from ultralytics import YOLO

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

model = YOLO("weights/best.pt")
classNames = ['Pothole']

@app.route("/", methods=["GET", "POST"])
def index():
    result_img = None
    result_video = None
    pothole_count = 0
    avg_conf = 0.0

    if request.method == "POST":
        file = request.files.get("file")

        # ✅ Error handling
        if not file or file.filename == "":
            return "❌ No file selected"

        filename = file.filename.lower()
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        conf_sum = 0.0

        # 🖼 IMAGE PROCESSING
        if filename.endswith((".jpg", ".jpeg", ".png")):
            img = cv2.imread(filepath)
            results = model(img)

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w, h = x2 - x1, y2 - y1

                    conf = math.ceil((box.conf[0] * 100)) / 100
                    cls = int(box.cls[0])
                    if conf > 0.3:
                        pothole_count += 1
                        conf_sum += box.conf[0]
                        cvzone.cornerRect(img, (x1, y1, w, h), t=2)
                        cvzone.putTextRect(
                            img,
                            f'{classNames[cls]} {conf}',
                            (x1, y1 - 10)
                        )

            result_path = os.path.join(RESULT_FOLDER, "img_" + file.filename)
            cv2.imwrite(result_path, img)
            avg_conf = conf_sum / pothole_count if pothole_count > 0 else 0.0

            result_img = result_path

        # 🎥 VIDEO PROCESSING
        elif filename.endswith((".mp4", ".avi", ".mov")):
            cap = cv2.VideoCapture(filepath)

            output_path = os.path.join(RESULT_FOLDER, "vid_" + file.filename)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            while True:
                success, img = cap.read()
                if not success:
                    break

                results = model(img, stream=True)

                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        w, h = x2 - x1, y2 - y1

                        conf = math.ceil((box.conf[0] * 100)) / 100
                        cls = int(box.cls[0])

                        if conf > 0.4:
                            pothole_count += 1
                            conf_sum += box.conf[0]
                            cvzone.cornerRect(img, (x1, y1, w, h), t=2)
                            cvzone.putTextRect(
                                img,
                                f'{classNames[cls]} {conf}',
                                (max(0, x1), max(35, y1)),
                                scale=1,
                                thickness=1
                            )

                out.write(img)

            cap.release()
            out.release()
            avg_conf = conf_sum / pothole_count if pothole_count > 0 else 0.0

            result_video = output_path

        else:
            return "❌ Unsupported file format"

    return render_template("index.html", result_img=result_img, result_video=result_video, pothole_count=pothole_count, avg_conf=f"{avg_conf:.2f}")

if __name__ == "__main__":
    app.run(debug=True)