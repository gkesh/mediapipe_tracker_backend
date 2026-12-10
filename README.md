# Landmarkers

Real-time tracking backend for driving a 3D model. It reads a webcam stream and runs [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) landmarkers for **face**, **hands** and **pose**, and adds a lightweight **emotion classifier** that works from facial blendshapes.

## Screenshots
|||
|---|---|
| ![Tracking example 1](screenshots/screen_angry.png) | ![Tracking example 2](screenshots/screen_surprised.png) |

## Features

- **Face tracking:** Face Landmarker with landmarks and 52 blendshape scores.
- **Hand tracking:** Hand Landmarker.
- **Pose tracking:** Pose Landmarker.
- **Emotion classification:** a gradient-boosting classifier over the 52 face blendshapes, with temporal smoothing and a confidence threshold. See [mediapipe_face_emotion_classifier](https://github.com/gkesh/mediapipe_face_emotion_classifier) for how the model is trained.

## Project structure

```
main.py                  # entry point: webcam loop
trackers/
  face.py                # face landmarker
  hand.py                # hand landmarker
  pose.py                # pose landmarker
  full.py                # combined tracking
  tasks/                 # MediaPipe .task model files (not committed)
classifiers/
  emotions.py            # EmotionClassifier
  classes.json           # class order for the classifier output
  weights/               # trained classifier (not committed)
```

## Setup

Developed on Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate
pip install mediapipe opencv-python numpy scikit-learn joblib
```

### MediaPipe models

The `.task` files are git-ignored. Download them into `trackers/tasks/`:

```bash
cd trackers/tasks
wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
wget https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
```

The classifier was trained against a specific `face_landmarker.task`, so use the same one for training and here. Blendshape values can shift between model releases.

### Emotion classifier weights

The `.joblib` weights are git-ignored too. Train them with the [classifier repo](https://github.com/gkesh/mediapipe_face_emotion_classifier) and copy the result to:

```
classifiers/weights/emotion_hgb.joblib
classifiers/classes.json
```

A joblib file depends on the scikit-learn version that created it, so install the same version here that you trained with:

```bash
pip install "scikit-learn==<training version>"
```

> For this project `version 1.8` was chosen due to some compatibility issues.

## Usage

Run from the project root so the relative paths resolve:

```bash
python main.py
```

### Emotion classifier API with FaceLandmarkers

```python
from classifiers.emotions import EmotionClassifier
from trackers.face import FaceDetector

face_detector = FaceDetector()
classifier = EmotionClassifier()

# ... Setup code to prepare image and configure the landmarker

detection_results = face_detector.track(img, timestamp)
label = classifier.classify(detection_result)
```

`classify` returns one of three kinds of value:

| Return value | Meaning |
|---|---|
| an emotion label (e.g. `"happy"`) | a face was found and the model is confident |
| `"uncertain"` | a face was found but the confidence is below the threshold |
| `None` | no face in the frame |

Probabilities are smoothed across frames with an exponential moving average, and the smoothing state is reset when the face is lost.

> To further remove the stutter in emotion classes, `"uncertain"` has been removed for now to show the most recently found class, which yielded better resutls overall.

## Notes

- Emotion output is a classification of the **facial expression**, not of internal emotional state.
- Accuracy is best for happy and surprise, and weaker for fear, sad and angry. Smoothing and thresholds can be tuned per class if a label rarely appears.
- Screenshot file names contain colons, which some operating systems (notably Windows) don't allow. Consider renaming them, for example `swash-2026-11-08_22-33-42.png`, and updating the links above.