from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
import cv2
import os


app = Flask(__name__)


UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
CASCADE_FILE = "haarcascade/haarcascade_frontalface_default.xml"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def allowed_file(filename):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():

    if "image" not in request.files:
        return "No image uploaded."

    file = request.files["image"]

    if file.filename == "":
        return "No image selected."

    if not allowed_file(file.filename):
        return "Invalid file type. Please upload JPG, JPEG, PNG, or WEBP."

    filename = secure_filename(file.filename)

    input_path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(input_path)

    image = cv2.imread(input_path)

    if image is None:
        return "Invalid image file."

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(CASCADE_FILE)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

    output_filename = "detected_" + filename
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)

    cv2.imwrite(output_path, image)

    return send_from_directory(
        OUTPUT_FOLDER,
        output_filename
    )


if __name__ == "__main__":
    app.run(debug=True)