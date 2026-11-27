"""Local face matching with a consented, locally enrolled gallery."""
from functools import lru_cache
from pathlib import Path

import cv2
import faiss
import numpy as np
from flask import Flask, render_template, request
from insightface.app import FaceAnalysis

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
GALLERY = Path("gallery.npz")
THRESHOLD = 0.65


def model():
    detector = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    detector.prepare(ctx_id=-1, det_size=(640, 640))
    return detector


@lru_cache(maxsize=1)
def matcher():
    with np.load(GALLERY, allow_pickle=False) as gallery:
        vectors = np.ascontiguousarray(gallery["vectors"], dtype=np.float32)
        labels = gallery["labels"].tolist()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return model(), index, labels


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/upload")
def upload():
    image = request.files.get("image")
    data = image.read() if image else b""
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        return render_template("index.html", error="Choose a readable image."), 400
    if not GALLERY.is_file():
        return render_template("index.html", error="Run enrollment first."), 503

    detector, index, labels = matcher()
    faces = detector.get(frame)
    if len(faces) != 1:
        return render_template("index.html", error="Use an image with exactly one face."), 400
    query = np.ascontiguousarray([faces[0].normed_embedding], dtype=np.float32)
    scores, matches = index.search(query, 1)
    score, match = float(scores[0, 0]), int(matches[0, 0])
    name = labels[match] if match >= 0 and score > THRESHOLD else "Unknown"
    return render_template("result.html", name=name, conf=f"{score:.2f}")


if __name__ == "__main__":
    app.run(host="127.0.0.1")
