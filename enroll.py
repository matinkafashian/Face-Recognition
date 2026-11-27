"""Build a local gallery from consented images in known_faces/<label>/."""
from pathlib import Path

import cv2
import numpy as np

from app import GALLERY, model

IMAGE_TYPES = {".jpeg", ".jpg", ".png"}


def main():
    detector = model()
    vectors, labels = [], []
    for path in sorted(Path("known_faces").glob("*/*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
            continue
        frame = cv2.imread(str(path))
        faces = detector.get(frame) if frame is not None else []
        if len(faces) == 1:
            vectors.append(faces[0].normed_embedding)
            labels.append(path.parent.name)
    if not vectors:
        raise SystemExit("No usable single-face images found in known_faces/<label>/.")
    np.savez_compressed(GALLERY, vectors=np.asarray(vectors, dtype=np.float32), labels=np.asarray(labels))
    print(f"Enrolled {len(labels)} images. Restart the demo to reload the gallery.")


if __name__ == "__main__":
    main()
