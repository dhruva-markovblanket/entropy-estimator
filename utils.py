"""
Utility functions for entropy-based uncertainty estimation.

This module provides functions to compute entropy and normalize it to
a confidence score for probability distributions.
"""
import torch


def entropy(probs: torch.Tensor) -> float:
    """
    Compute Shannon entropy of a probability distribution.
    
    Args:
        probs: Probability tensor with shape (n_classes,)
        
    Returns:
        Entropy value (higher = more uncertain)
        
    Raises:
        ValueError: If input is not a 1D tensor
    """
    if probs.dim() != 1:
        raise ValueError(f"Expected 1D tensor, got shape {probs.shape}")
    
    # Clamp to avoid log(0)
    probs = torch.clamp(probs, 1e-12, 1.0)
    return -(probs * torch.log(probs)).sum().item()


def confidence_score(probs: torch.Tensor) -> float:
    """
    Normalize entropy to a confidence score in [0, 1].
    
    Maps entropy to confidence such that:
    - confidence = 1.0: Perfect certainty (entropy = 0)
    - confidence = 0.0: Maximum uncertainty (entropy = max_H)
    
    Args:
        probs: Probability tensor with shape (n_classes,)
        
    Returns:
        Normalized confidence score in [0, 1]
        
    Raises:
        ValueError: If input is not a 1D tensor or is empty
    """
    if probs.dim() != 1:
        raise ValueError(f"Expected 1D tensor, got shape {probs.shape}")
    
    if len(probs) < 2:
        raise ValueError("Need at least 2 classes for meaningful confidence")
    
    # Compute entropy
    H = entropy(probs)
    
    # Compute maximum possible entropy (uniform distribution)
    max_H = torch.log(torch.tensor(len(probs), dtype=torch.float32)).item()
    
    # Normalize to [0, 1]
    return 1.0 - (H / max_H)

