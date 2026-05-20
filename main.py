import argparse
import os
import sys
import logging
from torch.utils.data import DataLoader

from harlem.utils import setup_logging, load_config, set_seed
from harlem.pipeline import run_zooming, run_extraction, run_pipeline
from harlem.dataset import RoCogDataset
from harlem.models.classifier import MambaClassification
from harlem.trainer import ModelTrainer

logger = logging.getLogger("harlem.main")

def main():
    setup_logging()
    
    parser = argparse.ArgumentParser(
        description="HARLEM: Enhanced Human Action Recognition using Landmark Extraction and Mamba-based Model"
    )
    
    # Global arguments
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML file")
    
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")
    
    # Zooming subcommand
    zoom_parser = subparsers.add_parser("zoom", help="Automated video zooming and cropping")
    zoom_parser.add_argument("--input", type=str, required=True, help="Input directory containing raw videos")
    zoom_parser.add_argument("--output", type=str, required=True, help="Output directory to save zoomed videos")
    
    # Extraction subcommand
    extract_parser = subparsers.add_parser("extract", help="Skeletal landmark and joint angle extraction")
    extract_parser.add_argument("--input", type=str, required=True, help="Input directory containing zoomed videos")
    extract_parser.add_argument("--output", type=str, required=True, help="Output directory to save text sequences")
    
    # Pipeline subcommand
    pipeline_parser = subparsers.add_parser("pipeline", help="Run end-to-end processing (zoom + extract)")
    pipeline_parser.add_argument("--input", type=str, required=True, help="Input directory containing raw videos")
    pipeline_parser.add_argument("--output", type=str, required=True, help="Output directory for final coordinate sequences")
    
    # Training subcommand
    train_parser = subparsers.add_parser("train", help="Train Mamba-based Action Classifier")
    
    # Scenario A: Train from folder scanning
    train_parser.add_argument("--train-dir", type=str, default=None, help="Directory containing train extracted .txt files")
    train_parser.add_argument("--test-dir", type=str, default=None, help="Directory containing test extracted .txt files")
    
    # Scenario B: Train from annotation file list (Kaggle/Dataset structure compatibility)
    train_parser.add_argument("--train-annotations", nargs="+", default=None, help="List of training annotation paths (.txt lists)")
    train_parser.add_argument("--train-dirs", nargs="+", default=None, help="List of corresponding training directories")
    train_parser.add_argument("--test-annotations", nargs="+", default=None, help="List of testing annotation paths (.txt lists)")
    train_parser.add_argument("--test-dirs", nargs="+", default=None, help="List of corresponding testing directories")

    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
        
    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)
        
    # Set seed
    set_seed(config.get("training", {}).get("seed", 42))

    if args.command == "zoom":
        run_zooming(args.input, args.output, config)
        
    elif args.command == "extract":
        run_extraction(args.input, args.output, config)
        
    elif args.command == "pipeline":
        run_pipeline(args.input, args.output, config)
        
    elif args.command == "train":
        # Load dataset
        train_dataset = None
        test_dataset = None
        
        # Determine how to build datasets
        if args.train_dir:
            logger.info(f"Loading training data recursively from folder: {args.train_dir}")
            train_dataset = RoCogDataset.from_directory(
                directory_path=args.train_dir,
                max_len=config.get("model", {}).get("seq_len", 256)
            )
            if args.test_dir:
                logger.info(f"Loading testing data recursively from folder: {args.test_dir}")
                test_dataset = RoCogDataset.from_directory(
                    directory_path=args.test_dir,
                    max_len=config.get("model", {}).get("seq_len", 256)
                )
        elif args.train_annotations and args.train_dirs:
            logger.info("Loading training dataset from annotation file lists")
            train_dataset = RoCogDataset.from_annotation_files(
                annotation_files=args.train_annotations,
                data_directories=args.train_dirs,
                max_len=config.get("model", {}).get("seq_len", 256)
            )
            if args.test_annotations and args.test_dirs:
                logger.info("Loading testing dataset from annotation file lists")
                test_dataset = RoCogDataset.from_annotation_files(
                    annotation_files=args.test_annotations,
                    data_directories=args.test_dirs,
                    max_len=config.get("model", {}).get("seq_len", 256)
                )
        else:
            logger.error("Invalid arguments for training. You must specify either --train-dir or BOTH --train-annotations and --train-dirs.")
            train_parser.print_help()
            sys.exit(1)
            
        if not train_dataset or len(train_dataset) == 0:
            logger.error("Training dataset is empty or could not be loaded.")
            sys.exit(1)
            
        # Create DataLoaders
        batch_size = config.get("training", {}).get("batch_size", 1024)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        test_loader = None
        if test_dataset and len(test_dataset) > 0:
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            
        # Initialize model
        model_cfg = config.get("model", {})
        logger.info(f"Initializing Mamba Classification Model...")
        model = MambaClassification(
            embed_dim=model_cfg.get("embed_dim", 14),
            d_state=model_cfg.get("d_state", 16),
            seq_len=model_cfg.get("seq_len", 256),
            expand_factor=model_cfg.get("expand_factor", 2),
            d_conv=model_cfg.get("d_conv", 4),
            n_class=model_cfg.get("n_class", 7),
            n_layers=model_cfg.get("n_layers", 1),
            n_heads=model_cfg.get("n_heads", 4)
        )
        
        # Train model
        trainer = ModelTrainer(model, config, train_loader, test_loader)
        trainer.fit()

if __name__ == "__main__":
    main()
