import os
import gc
import torch
import torch.nn as nn
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Handles model optimization, validation, checkpointing, and metric logging.
    """
    def __init__(self, model, config, train_loader, test_loader=None):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.test_loader = test_loader
        
        # Configure training parameters
        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 100)
        self.lr = train_cfg.get("lr", 0.001)
        self.checkpoint_dir = train_cfg.get("checkpoint_dir", "./checkpoints")
        self.wandb_project = train_cfg.get("wandb_project", "dsp-rocog")
        
        # Set device
        device_name = train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
        
        logger.info(f"ModelTrainer targeting device: {self.device}")
        
        # Wrap model in DataParallel if target is CUDA and multiple GPUs exist
        if self.device.type == "cuda" and torch.cuda.device_count() > 1:
            logger.info(f"Multi-GPU detected. Wrapping model in DataParallel across {torch.cuda.device_count()} GPUs.")
            self.model = nn.DataParallel(self.model)
            
        self.model.to(self.device)

        # Loss function & optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        # Track peak validation accuracy
        self.best_val_acc = 0.0
        
        # Setup directories
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Optional WandB setup
        self.use_wandb = False
        try:
            import wandb
            # Only init wandb if not running inside a testing environment
            if not os.environ.get("HARLEM_TESTING", False):
                wandb.init(
                    project=self.wandb_project,
                    config={
                        "learning_rate": self.lr,
                        "batch_size": train_cfg.get("batch_size", 1024),
                        "epochs": self.epochs,
                        "architecture": "4-Head Mamba Classifier"
                    }
                )
                self.use_wandb = True
                logger.info("WandB successfully initialized.")
        except ImportError:
            logger.warning("Weights & Biases (wandb) package not found. Skipping WandB logging.")
        except Exception as e:
            logger.warning(f"Failed to initialize WandB: {e}. Training metrics will be printed to stdout.")

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")
        
        for inputs, labels in progress_bar:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Record metrics
            total_loss += loss.item() * inputs.size(0)
            
            # Metrics (predictions vs ground truth)
            # labels are one-hot encoded (B, num_classes), outputs are logits/similar
            predicted_idx = torch.argmax(outputs.data, dim=1)
            target_idx = torch.argmax(labels, dim=1)
            
            total += labels.size(0)
            correct += (predicted_idx == target_idx).sum().item()
            
            # Memory cleaning for large sequence batches
            del inputs, labels, outputs
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            
            current_loss = loss.item()
            current_acc = correct / total
            progress_bar.set_postfix(loss=f"{current_loss:.4f}", acc=f"{current_acc:.4f}")
            
            if self.use_wandb:
                import wandb
                wandb.log({"train_batch_loss": current_loss, "train_batch_acc": current_acc})

        epoch_loss = total_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    def evaluate(self):
        if self.test_loader is None:
            return 0.0, 0.0
            
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item() * inputs.size(0)
                
                predicted_idx = torch.argmax(outputs.data, dim=1)
                target_idx = torch.argmax(labels, dim=1)
                
                total += labels.size(0)
                correct += (predicted_idx == target_idx).sum().item()
                
                del inputs, labels, outputs
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                
        eval_loss = total_loss / total
        eval_acc = correct / total
        return eval_loss, eval_acc

    def fit(self):
        """Runs the main training and evaluation loop."""
        logger.info(f"Starting training loop for {self.epochs} epochs.")
        
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            
            eval_loss, eval_acc = 0.0, 0.0
            if self.test_loader is not None:
                eval_loss, eval_acc = self.evaluate()
                
            # Log metrics
            metrics_msg = (
                f"Epoch {epoch+1:03d}/{self.epochs:03d} -> "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%"
            )
            if self.test_loader is not None:
                metrics_msg += f" | Val Loss: {eval_loss:.4f} | Val Acc: {eval_acc*100:.2f}%"
            logger.info(metrics_msg)
            
            if self.use_wandb:
                import wandb
                log_dict = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_acc": train_acc
                }
                if self.test_loader is not None:
                    log_dict.update({
                        "val_loss": eval_loss,
                        "val_acc": eval_acc
                    })
                wandb.log(log_dict)
                
            # Save checkpoints
            if self.test_loader is not None:
                # Save best accuracy checkpoint
                if eval_acc > self.best_val_acc:
                    self.best_val_acc = eval_acc
                    checkpoint_path = os.path.join(self.checkpoint_dir, "best_model.pth")
                    
                    # Handle DataParallel state dict saving
                    raw_model = self.model.module if hasattr(self.model, "module") else self.model
                    torch.save(raw_model.state_dict(), checkpoint_path)
                    logger.info(f"Checkpoint saved to {checkpoint_path} (Val Acc improved to {eval_acc*100:.2f}%)")
            else:
                # If no validation set, save model based on training accuracy
                if train_acc > self.best_val_acc:
                    self.best_val_acc = train_acc
                    checkpoint_path = os.path.join(self.checkpoint_dir, "best_model.pth")
                    raw_model = self.model.module if hasattr(self.model, "module") else self.model
                    torch.save(raw_model.state_dict(), checkpoint_path)
                    logger.info(f"Checkpoint saved to {checkpoint_path} (Train Acc improved to {train_acc*100:.2f}%)")

        if self.use_wandb:
            import wandb
            wandb.finish()
            
        logger.info(f"Training completed. Best recorded accuracy: {self.best_val_acc*100:.2f}%")
        return self.best_val_acc
