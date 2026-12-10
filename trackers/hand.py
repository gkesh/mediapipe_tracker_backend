from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

import threading
import mediapipe as mp
import numpy as np
import cv2

class HandDetector:
    MARGIN = 10  # pixels
    FONT_SIZE = 1
    FONT_THICKNESS = 1
    HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

    mp_hands = mp.tasks.vision.HandLandmarksConnections
    mp_drawing = mp.tasks.vision.drawing_utils
    mp_drawing_styles = mp.tasks.vision.drawing_styles

    def __init__(self):
        base_options = mp.tasks.BaseOptions(model_asset_path="trackers/tasks/hand_landmarker.task")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            result_callback=self.on_result,
        )

        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.annotations = None
        self.result_lock = threading.Lock()

    @staticmethod
    def draw(rgb_image, detection_result):
        if detection_result is None:
            return rgb_image

        hand_landmarks_list = detection_result.hand_landmarks
        handedness_list = detection_result.handedness
        annotated_image = np.copy(rgb_image)

        # Loop through the detected hands to visualize.
        for idx in range(len(hand_landmarks_list)):
            hand_landmarks = hand_landmarks_list[idx]
            handedness = handedness_list[idx]

            # Draw the hand landmarks.
            HandDetector.mp_drawing.draw_landmarks(
                annotated_image,
                hand_landmarks,
                HandDetector.mp_hands.HAND_CONNECTIONS,
                HandDetector.mp_drawing_styles.get_default_hand_landmarks_style(),
                HandDetector.mp_drawing_styles.get_default_hand_connections_style()
            )

            # Get the top left corner of the detected hand's bounding box.
            height, width, _ = annotated_image.shape
            x_coordinates = [landmark.x for landmark in hand_landmarks]
            y_coordinates = [landmark.y for landmark in hand_landmarks]
            text_x = int(min(x_coordinates) * width)
            text_y = int(min(y_coordinates) * height) - HandDetector.MARGIN

            # Draw handedness (left or right hand) on the image.
            cv2.putText(
                annotated_image, 
                f"{handedness[0].category_name}",
                (text_x, text_y), 
                cv2.FONT_HERSHEY_DUPLEX,
                HandDetector.FONT_SIZE, 
                HandDetector.HANDEDNESS_TEXT_COLOR, 
                HandDetector.FONT_THICKNESS,
                cv2.LINE_AA
            )
        
        return annotated_image

    def on_result(self, result, output_image, timestamp_ms: int):
        with self.result_lock:
            self.annotations = result
    
    def track(self, mp_image, timestamp_ms):
        self.landmarker.detect_async(mp_image, timestamp_ms,)

        with self.result_lock:
            current_frame_annotations = self.annotations
        
        return current_frame_annotations
