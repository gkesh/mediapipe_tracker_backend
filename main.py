#@markdown We implemented some functions to visualize the face landmark detection results. <br/> Run the following cell to activate the functions
from mediapipe import Image, ImageFormat
from trackers.face import FaceDetector
from trackers.hand import HandDetector
from classifiers.emotions import EmotionClassifier

import cv2
import time

def draw_landmarks_on_image(mp_image, landmarks, emotion):
    # Draw both hand and face tracking
    annotated_frame = FaceDetector.draw(mp_image.numpy_view(), landmarks["face"])
    annotated_frame = HandDetector.draw(annotated_frame, landmarks["hand"])
    
    if emotion is not None:
        annotated_frame = EmotionClassifier.draw(annotated_frame, emotion)

    return annotated_frame


def main():
    cap = cv2.VideoCapture(0)  # 0 = default camera
    f_index = 0
    fps = 30.0

    target_interval = 1.0 / fps

    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    try:
        # Initialize Detectors
        face_detector = FaceDetector()
        hand_detector = HandDetector()
        emotion_classifier = EmotionClassifier()

        landmarks = {
            "face": None,
            "hand": None
        }

        while True:
            start_time = time.perf_counter()
            
            ret, frame_bgr = cap.read()
            if not ret:
                break

            # Implement frame rate control

            # Convert BGR (height, width, 3) to RGB (height, width, 3)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Synchronous: processes every frame in order with monotonic timestamps (no frame drops)
            mp_image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)
            # cv2.imshow("Facial Tracking", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            timestamp_ms = time.monotonic_ns() // 1_000_000

            # Getting tracking data
            landmarks["face"] = face_detector.track(mp_image, timestamp_ms)
            landmarks["hand"] = hand_detector.track(mp_image, timestamp_ms)

            # Classify emotion
            emotion = emotion_classifier.classify(landmarks["face"])

            annotated_frame = draw_landmarks_on_image(mp_image, landmarks, emotion)
            cv2.imshow("Facial Tracking", cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))

            elapsed_time = time.perf_counter() - start_time
            sleep_time = target_interval - elapsed_time

            if sleep_time > 0:
                time.sleep(sleep_time)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Reset landmarks
        landmarks = {
            "face": None,
            "hand": None
        }
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()