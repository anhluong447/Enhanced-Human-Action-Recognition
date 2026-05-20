import torch
import torch.nn as nn
from harlem.models.mamba import Mamba, MambaConfig

class CosineSimilarityClassifier(nn.Module):
    """
    Cosine Similarity-based classification layer as defined in the HARLEM architecture.
    Measures the cosine similarity between normalized representations and class weights.
    """
    def __init__(self, input_size, num_classes):
        super(CosineSimilarityClassifier, self).__init__()
        self.num_classes = num_classes
        self.Wstar_layer = nn.Linear(input_size, num_classes, bias=False)

    def forward(self, x):
        # Prevent division by zero with small eps
        norm_z = x / torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-8)
        
        Wstar = self.Wstar_layer.weight.T
        norm_Wstar = Wstar / torch.norm(Wstar, p=2, dim=0, keepdim=True).clamp(min=1e-8)
        
        cosine_similarities = torch.mm(norm_z, norm_Wstar)
        return cosine_similarities

class MambaClassification(nn.Module):
    """
    4-Head Mamba Action Recognition Model.
    Processes skeletal sequences via 4 parallel Mamba encoders,
    concatenates their outputs, and performs cosine similarity classification.
    """
    def __init__(self, embed_dim=14, d_state=16, seq_len=256, expand_factor=2, 
                 d_conv=4, n_class=7, n_layers=1, n_heads=4):
        super(MambaClassification, self).__init__()
        self.n_heads = n_heads
        self.relu = nn.ReLU(inplace=True)
        
        # Configure and initialize the 4 parallel Mamba encoders
        self.config = MambaConfig(
            d_model=embed_dim,
            n_layers=n_layers,
            d_state=d_state,
            expand_factor=expand_factor,
            d_conv=d_conv
        )
        
        self.mamba1 = Mamba(self.config)
        self.mamba2 = Mamba(self.config)
        self.mamba3 = Mamba(self.config)
        self.mamba4 = Mamba(self.config)
        self.flatten = nn.Flatten()
        
        # Input size to CosineSimilarityClassifier: 4 * d_model * sequence_length
        self.cosine = CosineSimilarityClassifier(4 * embed_dim * seq_len, n_class)
        
    def forward(self, x):
        # x shape: (Batch, seq_len, embed_dim)
        x1 = self.flatten(self.mamba1(x))
        x2 = self.flatten(self.mamba2(x))
        x3 = self.flatten(self.mamba3(x))
        x4 = self.flatten(self.mamba4(x))
        
        # Concatenate features from all 4 branches
        features = torch.cat((x1, x2, x3, x4), dim=1)
        
        output = self.cosine(features)
        output = self.relu(output)
        return output
