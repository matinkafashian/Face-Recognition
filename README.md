# Face Recognition by Matin Kaffashianbilandi

A local Flask application that compares an image with an enrolled gallery. InsightFace extracts a face embedding and FAISS finds the nearest normalized embedding by cosine similarity.

## Run locally

1. Create a Python virtual environment and install the packages with **python -m pip install -r requirements.txt**.
2. Add single-face photos you have permission to use under **known_faces/<label>/**.
3. Run **python enroll.py**, then **python app.py**. Open **http://127.0.0.1:5000/**.
4. Submit a single-face image. A match above the demo threshold is shown with its similarity score.

The application processes the submitted image in memory. Source photos and generated galleries are kept local. The demo uses the InsightFace buffalo_l model pack. Consult the model terms for your use case. A similarity score is not a calibrated probability. This source version is intended for local demonstration.


## From upload to decision

```mermaid
flowchart LR
A[Decode image] --> B[Check gallery] --> C[Require one face] --> D[Normalized embedding] --> E[FAISS inner product]
E -->|Above 0.65| F[Nearest label]
E -->|Otherwise| G[Unknown]
```

The [upload handler](app.py) returns HTTP 400 for invalid input or an incorrect face count and 503 for a missing gallery. Restart the process after [enrollment](enroll.py) so the cached matcher loads the new gallery.

**Eight local checks passed:** home page, missing upload, unreadable file, missing gallery, zero faces, two faces, match and unknown. The checks used synthetic images, a simulated detector and real FAISS search. They do not measure biometric accuracy or validate the threshold for deployment.

[Reviewed source revision 7429b56](https://github.com/matinkafashian/Face-Recognition/tree/7429b567c1fbb0c028aecff99cdd2a6b638249b6)
