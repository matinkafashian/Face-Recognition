# Face Recognition by Matin Kaffashianbilandi

A local Flask application that compares an image with an enrolled gallery. InsightFace extracts a face embedding and FAISS finds the nearest normalized embedding by cosine similarity.

## Run locally

1. Create a Python virtual environment and install the packages with **python -m pip install -r requirements.txt**.
2. Add single-face photos you have permission to use under **known_faces/<label>/**.
3. Run **python enroll.py**, then **python app.py**. Open **http://127.0.0.1:5000/**.
4. Submit a single-face image. A match above the demo threshold is shown with its similarity score.

The application processes the submitted image in memory. Source photos and generated galleries are kept local. The demo uses the InsightFace buffalo_l model pack. Consult the model terms for your use case. A similarity score is not a calibrated probability. This source version is intended for local demonstration.
