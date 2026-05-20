import os
import cv2
import mediapipe as mp
import numpy as np
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class LandmarkExtractor:
    """
    Skeletal joint angle extraction from videos using MediaPipe Pose.
    Computes 14 joint angles representing upper and lower body movements.
    """
    def __init__(self, config):
        self.config = config
        self.static_image_mode = config.get("static_image_mode", False)
        self.min_detection_confidence = config.get("min_detection_confidence", 0.5)
        self.min_tracking_confidence = config.get("min_tracking_confidence", 0.5)

        # Joint triplets for angle calculations. Includes duplicates to match the 14-dimension model input.
        self.angle_points = [
            # Upper body
            (11, 13, 15),  # Left Shoulder-Elbow-Wrist
            (12, 14, 16),  # Right Shoulder-Elbow-Wrist
            (12, 11, 13),  # R_Shoulder-L_Shoulder-L_Elbow
            (11, 12, 14),  # L_Shoulder-R_Shoulder-R_Elbow
            (13, 11, 23),  # L_Elbow-L_Shoulder-L_Hip
            (14, 12, 24),  # R_Elbow-R_Shoulder-R_Hip
            (24, 23, 25),  # R_Hip-L_Hip-L_Knee
            (23, 24, 26),  # L_Hip-R_Hip-R_Knee
            # Torso and lower body
            (23, 25, 27),  # Left Hip-Knee-Ankle
            (24, 26, 28),  # Right Hip-Knee-Ankle
            (11, 23, 25),  # Left Shoulder-Hip-Knee
            (12, 24, 26),  # Right Shoulder-Hip-Knee
            (23, 25, 27),  # Left Hip-Knee-Ankle (Duplicate for 14-dim compatibility)
            (24, 26, 28),  # Right Hip-Knee-Ankle (Duplicate for 14-dim compatibility)
        ]

    @staticmethod
    def calculate_angle(a, b, c):
        """
        Calculates the angle (in radians) between three points.
        Point b is the vertex (mid point).
        """
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        radians = np.abs(np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0]))
        if radians > np.pi:
            radians = 2 * np.pi - radians
        return radians

    def extract_angles(self, video_path):
        """
        Processes a single video and returns a list of frame-by-frame joint angles (each of size 14).
        """
        mp_pose = mp.solutions.pose
        
        # Initialize Pose within the call to ensure thread safety
        pose_estimator = mp_pose.Pose(
            static_image_mode=self.static_image_mode,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        angles_sequence = []
        last_valid_angles = [0.0] * len(self.angle_points)  # Fallback for frames with no detection

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert image to RGB for MediaPipe
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                results = pose_estimator.process(image_rgb)
            except Exception as e:
                logger.warning(f"MediaPipe processing error: {e}")
                angles_sequence.append(last_valid_angles)
                continue

            frame_angles = []
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                for (a_idx, b_idx, c_idx) in self.angle_points:
                    # Get pixel coordinates
                    a = [landmarks[a_idx].x * frame_width, landmarks[a_idx].y * frame_height]
                    b = [landmarks[b_idx].x * frame_width, landmarks[b_idx].y * frame_height]
                    c = [landmarks[c_idx].x * frame_width, landmarks[c_idx].y * frame_height]

                    angle = self.calculate_angle(a, b, c)
                    frame_angles.append(angle)
                
                last_valid_angles = frame_angles
            else:
                # If no landmarks are detected, use the last valid frame's angles
                frame_angles = last_valid_angles

            angles_sequence.append(frame_angles)

        cap.release()
        pose_estimator.close()
        return angles_sequence

    def process_folder(self, input_folder, output_folder):
        """
        Batch extracts skeletal angles from all zoomed videos in input folder
        and writes joint angle sequences to individual text files.
        """
        os.makedirs(output_folder, exist_ok=True)
        supported_exts = ('.avi', '.mp4', '.mov', '.mkv')
        video_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_exts)]

        logger.info(f"Found {len(video_files)} videos for landmark extraction in: {input_folder}")

        for video_file in tqdm(video_files, desc="Extracting landmarks"):
            input_path = os.path.join(input_folder, video_file)
            
            # File name without extension + .txt
            base_name = os.path.splitext(video_file)[0]
            output_path = os.path.join(output_folder, f"{base_name}.txt")

            try:
                angles_list = self.extract_angles(input_path)
                with open(output_path, 'w') as f:
                    for frame_angles in angles_list:
                        f.write(','.join(map(str, frame_angles)) + '\n')
            except Exception as e:
                logger.error(f"Error extracting landmarks from {video_file}: {e}", exc_info=True)
