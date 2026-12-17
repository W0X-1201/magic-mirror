import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")
MODEL_PATH = os.path.join(DATA_DIR, "lbph_model.yml")
LABELS_PATH = os.path.join(DATA_DIR, "labels.json")

CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)

AR_ORDER = ["none", "hat", "glasses", "jacket"]
AR_FILES = {
    "hat": os.path.join(ASSETS_DIR, "hat.png"),
    "glasses": os.path.join(ASSETS_DIR, "glasses.png"),
    "jacket": os.path.join(ASSETS_DIR, "jacket.png"),
}


def ensure_data_dirs():
    os.makedirs(FACES_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def _load_labels():
    ensure_data_dirs()
    if os.path.exists(LABELS_PATH):
        try:
            with open(LABELS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {int(k): v for k, v in data.get("labels", {}).items()}
        except Exception:
            return {}
    return {}


def _save_labels(labels):
    ensure_data_dirs()
    data = {"labels": {str(k): v for k, v in labels.items()}}
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _next_label_id(labels):
    return (max(labels.keys()) + 1) if labels else 1


def analyze_skin(frame_bgr, face_box=None):
    """Simple skin analysis in Lab space. Returns metrics and comment."""
    try:
        if face_box is not None:
            x, y, w, h = face_box
            roi = frame_bgr[max(0, y): y + h, max(0, x): x + w]
        else:
            h, w = frame_bgr.shape[:2]
            roi = frame_bgr[int(h * 0.2): int(h * 0.8), int(w * 0.25): int(w * 0.75)]
        if roi.size == 0:
            raise ValueError("empty roi")
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_mean = float(np.mean(l))
        a_mean = float(np.mean(a))
        b_mean = float(np.mean(b))
        # crude redness/oiliness heuristics
        redness = max(0.0, a_mean - 135.0)
        yellowness = max(0.0, b_mean - 135.0)
        brightness = l_mean / 2.55  # 0-100 scale

        notes = []
        if brightness < 35:
            notes.append("low brightness")
        elif brightness > 70:
            notes.append("good brightness")
        if redness > 6:
            notes.append("slight redness")
        if yellowness > 8:
            notes.append("possible oiliness")
        if not notes:
            notes.append("balanced skin tone")
        return {
            "ok": True,
            "brightness": round(brightness, 1),
            "redness": round(redness, 2),
            "yellowness": round(yellowness, 2),
            "comment": ", ".join(notes),
        }
    except Exception:
        return {"ok": False, "brightness": None, "redness": None, "yellowness": None, "comment": "skin analysis unavailable"}


def _overlay_png(bg_bgr, overlay_rgba, x, y, target_w=None, target_h=None):
    if overlay_rgba is None:
        return bg_bgr
    oh, ow = overlay_rgba.shape[:2]
    if oh == 0 or ow == 0:
        return bg_bgr
    scale = 1.0
    if target_w is not None and ow > 0:
        scale = target_w / ow
    if target_h is not None and oh > 0:
        scale = target_h / oh
    new_w = max(1, int(ow * scale))
    new_h = max(1, int(oh * scale))
    overlay = cv2.resize(overlay_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)

    h, w = bg_bgr.shape[:2]
    x1, y1 = int(x), int(y)
    x2, y2 = x1 + new_w, y1 + new_h
    if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
        return bg_bgr

    ox1 = max(0, -x1)
    oy1 = max(0, -y1)
    ox2 = new_w - max(0, x2 - w)
    oy2 = new_h - max(0, y2 - h)
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)

    roi = bg_bgr[y1c:y2c, x1c:x2c]
    ov = overlay[oy1:oy2, ox1:ox2]
    if roi.size == 0 or ov.size == 0:
        return bg_bgr
    if ov.shape[2] == 4:
        alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
        color = ov[:, :, :3].astype(np.float32)
        roi[:] = (alpha * color + (1 - alpha) * roi.astype(np.float32)).astype(np.uint8)
    else:
        roi[:] = ov[:, :, :3]
    return bg_bgr


def _load_ar_image(name):
    path = AR_FILES.get(name)
    if not path or not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return img


class VisionAR:
    def __init__(self):
        ensure_data_dirs()
        self.ar_index = 0
        self.current_name = "Guest"
        self.current_label = None
        self.last_skin = {"ok": False, "comment": "no face"}
        self._overlay_cache = {}
        self._recognizer = None
        self._labels = _load_labels()
        self._last_train_mtime = 0
        self._reload_model()

    def _reload_model(self):
        self._recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._labels = _load_labels()
        if os.path.exists(MODEL_PATH):
            try:
                self._recognizer.read(MODEL_PATH)
                self._last_train_mtime = os.path.getmtime(MODEL_PATH)
            except Exception:
                self._recognizer = cv2.face.LBPHFaceRecognizer_create()
                self._last_train_mtime = 0
        else:
            self._last_train_mtime = 0

    def _maybe_reload(self):
        try:
            if os.path.exists(MODEL_PATH):
                m = os.path.getmtime(MODEL_PATH)
                if m != self._last_train_mtime:
                    self._reload_model()
        except Exception:
            pass

    def cycle_ar(self):
        self.ar_index = (self.ar_index + 1) % len(AR_ORDER)
        return AR_ORDER[self.ar_index]

    def get_ar_name(self):
        return AR_ORDER[self.ar_index]

    def register_face(self, name, frame_bgr):
        ensure_data_dirs()
        name = (name or "").strip() or f"User_{int(time.time())}"
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return {"ok": False, "message": "No face detected. Please face the camera."}

        # pick largest face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face_roi = gray[y:y + h, x:x + w]
        face_roi = cv2.resize(face_roi, (200, 200))

        labels = _load_labels()
        # reuse label if same name exists
        label_id = None
        for lid, lname in labels.items():
            if lname.lower() == name.lower():
                label_id = lid
                name = lname
                break
        if label_id is None:
            label_id = _next_label_id(labels)
            labels[label_id] = name
            _save_labels(labels)

        person_dir = os.path.join(FACES_DIR, str(label_id))
        os.makedirs(person_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(person_dir, f"{ts}.png")
        cv2.imwrite(filename, face_roi)

        train_result = self._train_model()
        self._reload_model()
        msg = f"Registered {name} (ID {label_id})."
        if not train_result["ok"]:
            msg += f" Training warning: {train_result['message']}"
        return {"ok": True, "message": msg, "label_id": label_id, "name": name, "samples": train_result.get("samples", 0)}

    def _train_model(self):
        labels = _load_labels()
        images = []
        y = []
        for lid, _ in labels.items():
            person_dir = os.path.join(FACES_DIR, str(lid))
            if not os.path.isdir(person_dir):
                continue
            for fn in os.listdir(person_dir):
                if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                path = os.path.join(person_dir, fn)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (200, 200))
                images.append(img)
                y.append(int(lid))
        if len(images) < 1:
            # remove model if empty
            if os.path.exists(MODEL_PATH):
                try:
                    os.remove(MODEL_PATH)
                except Exception:
                    pass
            return {"ok": False, "message": "No samples to train.", "samples": 0}
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(images, np.array(y))
        recognizer.write(MODEL_PATH)
        return {"ok": True, "message": "Model trained.", "samples": len(images)}

    def _recognize(self, gray_face):
        if not os.path.exists(MODEL_PATH) or not self._labels:
            return None, None
        try:
            self._maybe_reload()
            label_id, confidence = self._recognizer.predict(gray_face)
            # LBPH: lower confidence = better match. Use threshold.
            if confidence <= 85:
                name = self._labels.get(int(label_id), f"ID:{label_id}")
                return name, float(confidence)
            return None, float(confidence)
        except Exception:
            return None, None

    def _draw_ar(self, frame, face_box, ar_name):
        if ar_name == "none":
            return frame
        x, y, w, h = face_box
        overlay = _load_ar_image(ar_name)
        if overlay is None:
            # draw placeholder text only
            cv2.putText(frame, f"AR:{ar_name} (missing png)", (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return frame
        if ar_name == "hat":
            ow_target = int(w * 1.2)
            ox = x - int(w * 0.1)
            oy = y - int(h * 0.75)
            _overlay_png(frame, overlay, ox, oy, target_w=ow_target)
        elif ar_name == "glasses":
            ow_target = int(w * 0.9)
            ox = x + int(w * 0.05)
            oy = y + int(h * 0.25)
            _overlay_png(frame, overlay, ox, oy, target_w=ow_target)
        elif ar_name == "jacket":
            ow_target = int(w * 1.8)
            ox = x - int(w * 0.4)
            oy = y + int(h * 0.8)
            _overlay_png(frame, overlay, ox, oy, target_w=ow_target)
        return frame

    def process_frame(self, frame_bgr):
        """Mirror frame, detect/recognize face, apply AR and labels. Returns (frame, info)."""
        frame = cv2.flip(frame_bgr, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

        info = {
            "face_detected": False,
            "name": self.current_name,
            "ar": self.get_ar_name(),
            "skin": self.last_skin,
            "time": datetime.now().strftime("%H:%M:%S"),
        }

        if len(faces) > 0:
            # largest face
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            info["face_detected"] = True
            face_gray = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
            name, conf = self._recognize(face_gray)
            if name:
                self.current_name = name
                info["confidence"] = round(conf, 1) if conf is not None else None
            else:
                self.current_name = "Guest"
            info["name"] = self.current_name

            self.last_skin = analyze_skin(frame, (x, y, w, h))
            info["skin"] = self.last_skin

            # draw
            color = (0, 255, 0) if self.current_name != "Guest" else (0, 200, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{self.current_name}"
            if info.get("confidence") is not None and self.current_name != "Guest":
                label += f" ({info['confidence']:.0f})"
            cv2.putText(frame, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            ar_name = self.get_ar_name()
            self._draw_ar(frame, (x, y, w, h), ar_name)
            skin_text = f"Skin: {self.last_skin.get('comment', 'n/a')}"
            cv2.putText(frame, skin_text, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            self.current_name = "Guest"
            info["name"] = "Guest"
            info["skin"] = {"ok": False, "comment": "no face detected"}
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # HUD
        cv2.putText(frame, f"AR: {self.get_ar_name()}", (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 0), 2)
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        return frame, info
