import json
import cv2
import joblib
import numpy as np

from PIL import Image


class EmotionClassifier:
    colored_labels = None

    def __init__(
        self,
        model_path="classifiers/weights/emotion_hgb.joblib",
        labels_path="classifiers/classes.json",
    ):
        with open(labels_path, "r", encoding="utf-8") as f:
            raw_labels = json.load(f)

        EmotionClassifier.colored_labels = {
            str(k).lower(): tuple(int(c) for c in v) for k, v in raw_labels.items()
        }
        self.model = joblib.load(model_path)
        self.classes = np.array(list(self.colored_labels.keys()), dtype=str)
        self.v = np.zeros((1, 52), dtype=np.float32)
        self.smooth = None
        self.last_emotion = None
    
    @staticmethod
    def _to_writable_rgb_array(image):
        if hasattr(image, "numpy_view"):
            arr = image.numpy_view()
        elif isinstance(image, Image.Image):
            arr = np.asarray(image.convert("RGB"))
        else:
            arr = np.asarray(image)

        return np.ascontiguousarray(np.array(arr, dtype=np.uint8, copy=True))

    @staticmethod
    def draw(
        image,
        emotion,
        margin=16,
        font_scale=0.9,
        thickness=2,
    ):
        annotated_image = EmotionClassifier._to_writable_rgb_array(image)

        normalized_labels = {
            str(k).lower(): tuple(int(c) for c in v) for k, v in EmotionClassifier.colored_labels.items()
        }
        key = str(emotion).lower()
        color = normalized_labels.get(key, (255, 255, 255))
        label = key.upper()

        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

        frame_h, frame_w = annotated_image.shape[:2]
        x = max(margin, frame_w - text_w - margin)
        y = min(frame_h - margin, margin + text_h)

        cv2.putText(
            annotated_image,
            label,
            (x + 2, y + 2),
            font,
            font_scale,
            (0, 0, 0),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated_image,
            label,
            (x, y),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        return annotated_image

    def classify(self, result, alpha=0.4, thresh=0.5):
        if (
            result is None
            or not getattr(result, "face_blendshapes", None)
            or len(result.face_blendshapes) == 0
        ):
            return str(self.classes[-1])

        if not result.face_blendshapes:
            self.smooth = None
            return None
        for i, c in enumerate(result.face_blendshapes[0]):
            self.v[0, i] = c.score
        p = self.model.predict_proba(self.v)[0]
        self.smooth = p if self.smooth is None else (1 - alpha) * self.smooth + alpha * p
        
        # Base classification
        # i = self.smooth.argmax()
        # return (self.classes[i] if self.smooth[i] > thresh else "uncertain")

        # Model bias adjusted classification
        THRESH = {"sad": 0.25, "fear": 0.25, "angry": 0.4, "disgust": 0.25}   # default 0.5 for the rest

        i = self.smooth.argmax()
        label = self.classes[i]
        th = THRESH.get(label, 0.5)
        
        # Uncertainty based
        # return label if self.smooth[i] > th else "uncertain"

        # Stable emotions if uncertain
        if self.smooth[i] > th:
            self.last_emotion = label
            return label
        else:
            return self.last_emotion
