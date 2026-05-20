import unittest
import torch
import os

# Set testing environment variable to prevent WandB initializing during tests
os.environ["HARLEM_TESTING"] = "True"

from harlem.models.pscan import pscan
from harlem.models.mamba import MambaConfig, Mamba
from harlem.models.classifier import CosineSimilarityClassifier, MambaClassification

class TestModels(unittest.TestCase):
    def setUp(self):
        self.batch_size = 4
        self.seq_len = 32  # Keep sequence length small for fast unit tests
        self.embed_dim = 14
        self.num_classes = 7

    def test_pscan_shapes(self):
        """Verifies that the parallel scan operation works and yields matching dimensions."""
        B, L, D, N = 2, 8, 4, 3
        A = torch.randn(B, L, D, N, requires_grad=True)
        X = torch.randn(B, L, D, N, requires_grad=True)
        
        # Forward pass
        H = pscan(A, X)
        self.assertEqual(H.shape, (B, L, D, N))
        
        # Backward pass (gradient flow check)
        loss = H.sum()
        loss.backward()
        self.assertIsNotNone(A.grad)
        self.assertIsNotNone(X.grad)

    def test_cosine_similarity_classifier(self):
        """Checks the output dimensions and behavior of the CosineSimilarityClassifier."""
        input_size = 128
        classifier = CosineSimilarityClassifier(input_size=input_size, num_classes=self.num_classes)
        x = torch.randn(self.batch_size, input_size)
        
        out = classifier(x)
        self.assertEqual(out.shape, (self.batch_size, self.num_classes))
        
        # Cosine similarity is mathematically in range [-1.0, 1.0]
        self.assertTrue((out >= -1.05).all() and (out <= 1.05).all())

    def test_mamba_classification_flow(self):
        """Validates that a full mock input sequence flows correctly through the Mamba classification model."""
        model = MambaClassification(
            embed_dim=self.embed_dim,
            d_state=8,
            seq_len=self.seq_len,
            expand_factor=2,
            d_conv=3,
            n_class=self.num_classes,
            n_layers=1,
            n_heads=2
        )
        
        # Input shape: (Batch, sequence_length, embedding_dim)
        x = torch.randn(self.batch_size, self.seq_len, self.embed_dim)
        
        # Forward pass
        out = model(x)
        
        # Output shape should be (Batch, Classes)
        self.assertEqual(out.shape, (self.batch_size, self.num_classes))
        
        # Output values should be non-negative due to the ReLU activation at the end of the pipeline
        self.assertTrue((out >= 0.0).all())
        
        # Backward pass gradient verification
        loss = out.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Parameter {name} has no gradient.")

if __name__ == "__main__":
    unittest.main()
