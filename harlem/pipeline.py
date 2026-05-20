import os
import logging
from harlem.zooming.zoomer import VideoZoomer
from harlem.landmarks.extractor import LandmarkExtractor

logger = logging.getLogger(__name__)

def run_zooming(input_dir, output_dir, config):
    """
    Runs Pass 1 and Pass 2 YOLOv5 zooming on all videos in input_dir,
    and writes zoomed results to output_dir.
    """
    logger.info("Starting zooming step...")
    zoomer_config = config.get("zooming", {})
    zoomer = VideoZoomer(zoomer_config)
    zoomer.process_folder(input_dir, output_dir)
    logger.info(f"Zooming step complete. Zoomed videos written to: {output_dir}")

def run_extraction(input_dir, output_dir, config):
    """
    Runs MediaPipe landmarks extraction on zoomed videos in input_dir,
    calculates angles, and writes txt coordinate sequences to output_dir.
    """
    logger.info("Starting landmarks extraction step...")
    landmarks_config = config.get("landmarks", {})
    extractor = LandmarkExtractor(landmarks_config)
    extractor.process_folder(input_dir, output_dir)
    logger.info(f"Landmarks extraction complete. Sequences written to: {output_dir}")

def run_pipeline(input_dir, output_dir, config):
    """
    Runs the complete sequence:
    1. Raw Videos (input_dir) -> Zoomed Videos (temp_zoomed_dir)
    2. Zoomed Videos -> Extracted Text Landmark Angles (output_dir)
    """
    logger.info("Executing end-to-end processing pipeline...")
    
    # Setup temporary directory for zoomed intermediate results
    temp_zoomed_dir = os.path.join(output_dir, "temp_zoomed")
    os.makedirs(temp_zoomed_dir, exist_ok=True)
    
    # Run Zooming
    run_zooming(input_dir, temp_zoomed_dir, config)
    
    # Run Extraction
    run_extraction(temp_zoomed_dir, output_dir, config)
    
    # Clean up intermediate directory optionally or log it
    logger.info(f"Pipeline executed successfully. Outputs are available at {output_dir}")
