import os
import torch
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)

# Default label map matching the RoCoG-v2 dataset classes
DEFAULT_LABEL_MAP = {
    'Advance': 0, 
    'Attention': 1,
    'Rally': 2, 
    'MoveForward': 3, 
    'Halt': 4,
    'FollowMe': 5, 
    'MoveInReverse': 6
}

def load_angles(file_path):
    """Loads skeletal joint angles from a comma-separated text file."""
    angles_list = []
    with open(file_path, 'r') as file:
        for line in file:
            try:
                line_str = line.strip()
                if not line_str:
                    continue
                frame_angles = list(map(float, line_str.split(',')))
                angles_list.append(frame_angles)
            except Exception as e:
                # Silently skip malformed lines (like header or empty lines)
                continue
    return angles_list

def pad_and_resize(sequence, max_length=256):
    """
    Pads sequence with zeros if shorter than max_length,
    or interpolates (resizes) it linearly if longer.
    """
    if len(sequence) <= max_length:
        pad_amount = max_length - len(sequence)
        # Pad along the temporal dimension (dim 0)
        # pad tuple format in PyTorch F.pad is: (left, right, top, bottom, ...) starting from last dimension.
        # sequence is (L, D), we pad L (dim 0). So we pad (0, 0) for dim 1, and (0, pad_amount) for dim 0.
        padded_sequence = torch.nn.functional.pad(sequence, (0, 0, 0, pad_amount), mode='constant', value=0)
        return padded_sequence
    else:
        # Resize sequence using linear interpolation
        # sequence shape: (L, D) -> (1, D, L) for interpolation
        sequence = sequence.unsqueeze(0).permute(0, 2, 1)
        resized_sequence = torch.nn.functional.interpolate(
            sequence, 
            size=max_length, 
            mode='linear', 
            align_corners=False
        ).permute(0, 2, 1).squeeze(0) # (1, D, L) -> (1, L, D) -> (L, D)
        return resized_sequence

class RoCogDataset(Dataset):
    """
    PyTorch Dataset for RoCoG action recognition joint angle sequences.
    """
    def __init__(self, file_paths, max_len=256, label_map=None):
        self.file_paths = file_paths
        self.max_len = max_len
        self.label_map = label_map if label_map is not None else DEFAULT_LABEL_MAP
        self.num_classes = len(self.label_map)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        
        # Determine label from folder name (split by slash, get second to last element)
        normalized_path = file_path.replace('\\', '/')
        folder_name = normalized_path.split('/')[-2]
        
        if folder_name not in self.label_map:
            # Attempt case-insensitive or fallback
            matched_key = None
            for key in self.label_map:
                if key.lower() == folder_name.lower():
                    matched_key = key
                    break
            if matched_key:
                class_idx = self.label_map[matched_key]
            else:
                # Default fallback class if name not in map
                class_idx = 0
        else:
            class_idx = self.label_map[folder_name]

        label = torch.eye(self.num_classes)[class_idx]

        try:
            angles = load_angles(file_path)
            if len(angles) == 0:
                # Fallback to loading first index if this file is empty
                return self.__getitem__(0)
            inputs = torch.Tensor(angles)
        except Exception as e:
            logger.warning(f"Error loading {file_path}: {e}. Falling back to first item.")
            return self.__getitem__(0)

        inputs = pad_and_resize(inputs, self.max_len)
        return inputs, label

    @classmethod
    def from_directory(cls, directory_path, max_len=256, label_map=None):
        """
        Scans a directory recursively and builds the dataset from all .txt files found.
        """
        file_paths = []
        for root, _, files in os.walk(directory_path):
            for file in files:
                if file.lower().endswith('.txt'):
                    file_paths.append(os.path.join(root, file))
        
        logger.info(f"Loaded {len(file_paths)} sample paths recursively from {directory_path}")
        return cls(file_paths, max_len=max_len, label_map=label_map)

    @classmethod
    def from_annotation_files(cls, annotation_files, data_directories, max_len=256, label_map=None):
        """
        Parses RoCoG annotation text files (lists of paths) and maps them to local directory paths.
        
        Args:
            annotation_files: List of file paths pointing to training/testing lists (e.g. syn_ground_train.txt)
            data_directories: Corresponding root directories containing the actual txt files.
        """
        file_paths = []
        
        for annotation_path, base_dir in zip(annotation_files, data_directories):
            if not os.path.exists(annotation_path):
                logger.warning(f"Annotation file not found: {annotation_path}")
                continue
                
            with open(annotation_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # The line format might be '/kaggle/input/rocog-v2/syn_ground/walking_side/video_001.mp4' or similar.
                # We split and rebuild the local path: target_dir/class_name/video_name.txt
                # Replace file extension with .txt
                parts = line.replace('\\', '/').split('/')
                # The video category (class) and filename are the last two components.
                if len(parts) >= 2:
                    class_name = parts[-2]
                    video_name = os.path.splitext(parts[-1])[0] + '.txt'
                    local_path = os.path.join(base_dir, class_name, video_name)
                    if os.path.exists(local_path):
                        file_paths.append(local_path)
                    else:
                        # Also check if it's placed directly under base_dir
                        alt_path = os.path.join(base_dir, video_name)
                        if os.path.exists(alt_path):
                            file_paths.append(alt_path)
                        else:
                            # Log warning but do not crash
                            logger.debug(f"File listed in annotation does not exist locally: {local_path}")
                            
        logger.info(f"Loaded {len(file_paths)} paths matching annotation lists.")
        return cls(file_paths, max_len=max_len, label_map=label_map)
