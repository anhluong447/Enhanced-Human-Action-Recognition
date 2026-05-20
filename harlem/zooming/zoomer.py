import os
import cv2
import torch
import numpy as np
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class VideoZoomer:
    """
    Automated video zooming and centralization using a two-pass YOLOv5 object detector
    coupled with a spatial moving average smoothing filter.
    """
    def __init__(self, config):
        self.config = config
        self.fixed_width = config.get("fixed_width", 480)
        self.fixed_height = config.get("fixed_height", 800)
        self.padding = config.get("padding", 50)
        self.smoothing_window = config.get("smoothing_window", 5)
        self.yolo_model_name = config.get("yolo_model", "yolov5s")
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initializing YOLOv5 Zoomer using model: {self.yolo_model_name} on device: {self.device}")
        
        # Load YOLOv5 model from PyTorch Hub
        # Redirect cache to avoid root permission issues
        torch.hub.set_dir(os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub"))
        self.model = torch.hub.load("ultralytics/yolov5", self.yolo_model_name, pretrained=True, verbose=False)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def moving_average(data, window_size):
        if len(data) < window_size:
            return np.array(data)
        cumsum = np.cumsum(data, dtype=float)
        cumsum[window_size:] = cumsum[window_size:] - cumsum[:-window_size]
        return cumsum[window_size - 1:] / window_size

    def process_video(self, input_path, output_path):
        """
        Executes the two-pass auto-zooming and cropping on a single video file.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")
            
        logger.info(f"Processing video: {input_path}")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {input_path}")

        # First pass: Identify the maximum bounding box size of the person over the entire video
        max_width, max_height = 0, 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLOv5 detection
            with torch.no_grad():
                results = self.model(frame)

            # Extract detections (x_min, y_min, x_max, y_max, confidence, class_id)
            detections = results.xyxy[0].cpu().numpy()
            
            for detection in detections:
                x_min, y_min, x_max, y_max, confidence, class_id = detection
                if int(class_id) == 0:  # Class 0 represents 'person' in COCO
                    bbox_width = x_max - x_min
                    bbox_height = y_max - y_min
                    
                    if bbox_width > max_width:
                        max_width = bbox_width
                    if bbox_height > max_height:
                        max_height = bbox_height

        cap.release()

        # If no person was detected, fallback to default cropping box (e.g. half frame size)
        if max_width == 0 or max_height == 0:
            logger.warning(f"No person detected in {input_path}. Falling back to default dimensions.")
            max_width, max_height = 200, 400

        # Second pass: Apply consistent bounding box size centered on the person, with MA smoothing
        cap = cv2.VideoCapture(input_path)
        
        bboxes_x_min, bboxes_y_min = [], []
        bboxes_x_max, bboxes_y_max = [], []
        
        out = None
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            with torch.no_grad():
                results = self.model(frame)

            detections = results.xyxy[0].cpu().numpy()
            highest_confidence_person = None
            largest_bbox_area = 0.0

            # Find the person bounding box with largest area (or highest confidence)
            for detection in detections:
                x_min, y_min, x_max, y_max, confidence, class_id = detection
                if int(class_id) == 0:
                    area = (x_max - x_min) * (y_max - y_min)
                    if area > largest_bbox_area:
                        largest_bbox_area = area
                        highest_confidence_person = (x_min, y_min, x_max, y_max)

            if highest_confidence_person:
                x_min, y_min, x_max, y_max = highest_confidence_person
                
                # Calculate center coordinates
                center_x = (x_min + x_max) / 2
                # Slightly offset center_y if desired or keep simple center
                center_y = (y_min + y_max) / 2
                
                # Compute raw bounding box limits with padding
                bboxes_x_min.append(center_x - max_width / 2 - self.padding)
                bboxes_y_min.append(center_y - max_height / 2 - self.padding)
                bboxes_x_max.append(center_x + max_width / 2 + self.padding)
                bboxes_y_max.append(center_y + max_height / 2 + self.padding)

                # Smooth the track using Moving Average
                if len(bboxes_x_min) >= self.smoothing_window:
                    smoothed_x_min = self.moving_average(bboxes_x_min, self.smoothing_window)[-1]
                    smoothed_y_min = self.moving_average(bboxes_y_min, self.smoothing_window)[-1]
                    smoothed_x_max = self.moving_average(bboxes_x_max, self.smoothing_window)[-1]
                    smoothed_y_max = self.moving_average(bboxes_y_max, self.smoothing_window)[-1]
                else:
                    smoothed_x_min = bboxes_x_min[-1]
                    smoothed_y_min = bboxes_y_min[-1]
                    smoothed_x_max = bboxes_x_max[-1]
                    smoothed_y_max = bboxes_y_max[-1]

                # Constrain bounding boxes to frame limits
                h_orig, w_orig = frame.shape[:2]
                smoothed_x_min = int(max(0, smoothed_x_min))
                smoothed_y_min = int(max(0, smoothed_y_min))
                smoothed_x_max = int(min(w_orig, smoothed_x_max))
                smoothed_y_max = int(min(h_orig, smoothed_y_max))

                # Extract Region of Interest and resize
                cropped = frame[smoothed_y_min:smoothed_y_max, smoothed_x_min:smoothed_x_max]
                
                # Check for empty crop
                if cropped.size > 0:
                    resized = cv2.resize(cropped, (self.fixed_width, self.fixed_height))
                else:
                    resized = cv2.resize(frame, (self.fixed_width, self.fixed_height))
            else:
                # If no detection on this frame, fallback to resizing entire frame
                resized = cv2.resize(frame, (self.fixed_width, self.fixed_height))

            # Initialize video writer on first valid frame
            if out is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Compatible codec across platforms
                out = cv2.VideoWriter(output_path, fourcc, 30.0, (self.fixed_width, self.fixed_height))

            out.write(resized)
            frame_count += 1

        cap.release()
        if out is not None:
            out.release()
            
        logger.info(f"Finished auto-zooming. {frame_count} frames exported to: {output_path}")

    def process_folder(self, input_folder, output_folder):
        """
        Batch processes all supported video formats in the input folder.
        """
        os.makedirs(output_folder, exist_ok=True)
        supported_exts = ('.avi', '.mp4', '.mov', '.mkv')
        video_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_exts)]
        
        logger.info(f"Found {len(video_files)} video files in: {input_folder}")
        
        for video_file in tqdm(video_files, desc="Zooming videos"):
            input_path = os.path.join(input_folder, video_file)
            output_path = os.path.join(output_folder, f"zoomed_{video_file}")
            try:
                self.process_video(input_path, output_path)
            except Exception as e:
                logger.error(f"Error processing video {video_file}: {e}", exc_info=True)
