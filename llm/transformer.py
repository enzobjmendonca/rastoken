"""
Transformer model architecture for financial forecasting.

This module implements a modern causal transformer model designed specifically for
financial market data forecasting. It uses proper causal attention masking
to ensure autoregressive generation without lookahead bias.

Features:
- Sinusoidal positional encoding for better generalization
- Modern transformer practices (GELU activation, pre-normalization)
- Proper parameter initialization
- Support for attention masks and padding
- Configurable architecture via ModelConfig
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


def get_device():
    """
    Get the best available device (GPU if available, otherwise CPU).
    
    Returns:
        torch.device: The device to use for computations
    """
    if torch.cuda.is_available():
        # Use the first available GPU (usually the main one)
        device = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("CUDA not available, using CPU")
    return device


# Global device variable
DEVICE = get_device()


@dataclass
class ModelConfig:
    """
    Configuration class for the MarketTransformer model.
    
    This dataclass provides a clean way to manage model hyperparameters
    and makes it easy to save/load model configurations.
    
    Attributes:
        vocab_size: Size of the token vocabulary
        d_model: Dimension of the model embeddings
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
        dim_feedforward: Dimension of the feedforward network
        dropout: Dropout probability
        max_seq_len: Maximum sequence length for positional encoding
        pad_token_id: Token ID used for padding
        position_encoding_type: Type of positional encoding ('sinusoidal' or 'learnable')
    """
    vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 2048
    pad_token_id: int = 0
    position_encoding_type: str = "sinusoidal"  # 'sinusoidal' or 'learnable'


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding implementation.
    
    This uses fixed sinusoidal patterns to encode positional information,
    which generalizes better to unseen sequence lengths than learnable
    positional embeddings.
    
    Advantages:
    - Works with any sequence length (infinite generalization)
    - No additional parameters to train
    - Built-in mathematical structure for relative positions
    - Perfect for cyclical patterns in financial data
    
    Args:
        d_model: Dimension of the model
        max_len: Maximum sequence length to support
        dropout: Dropout probability
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        seq_len = x.size(1)
        
        # Generate positional encoding dynamically if sequence is longer than buffer
        if seq_len > self.pe.size(1):
            pe_extended = self._generate_pe(seq_len, self.d_model, x.device)
            x = x + pe_extended[:, :seq_len]
        else:
            x = x + self.pe[:, :seq_len]
        
        return self.dropout(x)
    
    def _generate_pe(self, max_len: int, d_model: int, device: torch.device) -> torch.Tensor:
        """Generate positional encoding dynamically for longer sequences."""
        pe = torch.zeros(max_len, d_model, device=device)
        position = torch.arange(0, max_len, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, device=device).float() * 
                           (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # [1, max_len, d_model]


class LearnablePositionalEncoding(nn.Module):
    """
    Learnable positional encoding implementation.
    
    This uses trainable embeddings to encode positional information.
    The model learns optimal position representations during training.
    
    Advantages:
    - Can learn task-specific position patterns
    - May perform better for fixed-length sequences
    - Flexible to adapt to specific data characteristics
    
    Disadvantages:
    - Limited to maximum training sequence length
    - Requires additional parameters and training
    - May overfit to specific position patterns
    
    Args:
        d_model: Dimension of the model
        max_len: Maximum sequence length to support
        dropout: Dropout probability
    """
    
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len
        
        # Learnable position embeddings
        self.pos_embedding = nn.Embedding(max_len, d_model)
        
        # Initialize with small random values (similar to token embeddings)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        seq_len = x.size(1)
        device = x.device
        
        # Check if sequence length exceeds maximum
        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds maximum learnable position length {self.max_len}. "
                f"Consider using sinusoidal encoding for longer sequences."
            )
        
        # Create position indices
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)  # [1, T]
        
        # Get position embeddings and add to input
        pos_emb = self.pos_embedding(positions)  # [1, T, D]
        x = x + pos_emb
        
        return self.dropout(x)


class MarketTransformer(nn.Module):
    """
    Modern transformer model architecture for market data forecasting.
    
    This class implements a causal transformer with modern best practices that can 
    predict future market movements based on historical tokenized data. It supports:
    - **Flexible positional encoding**: Choose between sinusoidal or learnable
    - **GELU activation** and pre-normalization for improved training
    - **Proper parameter initialization** following modern LM practices
    - **Support for attention masks and padding** for variable-length sequences
    
    **Positional Encoding Options:**
    - `sinusoidal`: Fixed mathematical patterns, infinite length generalization
    - `learnable`: Trainable embeddings, can adapt to task-specific patterns
    
    Attributes:
        cfg (ModelConfig): Model configuration
        token_emb (nn.Embedding): Token embedding layer with padding support
        pos_enc (Union[SinusoidalPositionalEncoding, LearnablePositionalEncoding]): 
            Positional encoding (type determined by cfg.position_encoding_type)
        transformer (nn.TransformerEncoder): Transformer encoder layers
        lm_head (nn.Linear): Output projection layer
        
    Examples:
        >>> # Sinusoidal encoding (recommended for financial time series)
        >>> config = ModelConfig(vocab_size=128, d_model=256, position_encoding_type="sinusoidal")
        >>> model = MarketTransformer(config)
        
        >>> # Learnable encoding (for experimentation)
        >>> config = ModelConfig(vocab_size=128, d_model=256, position_encoding_type="learnable")
        >>> model = MarketTransformer(config)
        
        >>> output = model(input_tokens)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """
        Initialize the transformer model with modern best practices.
        
        Args:
            cfg: Model configuration containing all hyperparameters
        """
        super().__init__()
        self.cfg = cfg
        
        # Validate position encoding type
        if cfg.position_encoding_type not in ["sinusoidal", "learnable"]:
            raise ValueError(
                f"Invalid position_encoding_type: {cfg.position_encoding_type}. "
                f"Must be 'sinusoidal' or 'learnable'."
            )
        
        # Token embedding with padding support
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        
        # Choose positional encoding type based on configuration
        if cfg.position_encoding_type == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(
                cfg.d_model, max_len=cfg.max_seq_len, dropout=cfg.dropout
            )
        else:  # learnable
            self.pos_enc = LearnablePositionalEncoding(
                cfg.d_model, max_len=cfg.max_seq_len, dropout=cfg.dropout
            )

        # Modern transformer encoder with best practices
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",       # GELU is more effective than ReLU
            norm_first=True,         # Pre-normalization for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)
        
        # Output projection layer
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        # Initialize parameters with proper scaling
        self._reset_parameters()
        
        # Move model to GPU
        self.to(DEVICE)

    def _reset_parameters(self) -> None:
        """
        Initialize model parameters with proper scaling for stable training.
        
        Uses the same initialization scheme as modern language models:
        - Normal distribution with std=0.02 for embeddings and linear layers
        - Zero initialization for biases
        """
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)

    def generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Generate causal attention mask to prevent looking at future tokens.
        
        Args:
            seq_len: Length of the sequence
            device: Device to create the mask on
            
        Returns:
            Boolean mask where True means the position should be masked
        """
        # Shape [T, T] for nn.Transformer uses different mask semantics, but with batch_first=True
        # we still pass [T, T]. True means masked (infinite negative), so we build upper triangular.
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through the transformer model with causal attention.
        
        Args:
            input_ids: Input tensor of shape (batch_size, seq_len) containing token indices
            attention_mask: Optional attention mask of shape (batch_size, seq_len) where 
                          1 indicates valid tokens and 0 indicates padding
            
        Returns:
            Output tensor of shape (batch_size, seq_len, vocab_size) containing logits
            
        Example:
            >>> output = model(input_tokens)
            >>> # output contains logits for each token position
            >>> 
            >>> # With attention mask for padded sequences
            >>> output = model(input_tokens, attention_mask=mask)
        """
        # input_ids: [B, T]
        device = input_ids.device
        
        # Ensure input is on the correct device and 2D
        input_ids = input_ids.to(DEVICE)
        if len(input_ids.shape) > 2:
            input_ids = input_ids.squeeze()
        
        # Get token embeddings
        x = self.token_emb(input_ids)  # [B, T, D]
        
        # Add positional encoding
        x = self.pos_enc(x)
        
        # Generate causal mask
        seq_len = input_ids.size(1)
        causal_mask = self.generate_causal_mask(seq_len, device)
        
        # Prepare padding mask if attention_mask is provided
        src_key_padding_mask = None
        if attention_mask is not None:
            attention_mask = attention_mask.to(DEVICE)
            # src_key_padding_mask: True for positions that should be masked (padding)
            src_key_padding_mask = (attention_mask == 0)
        
        # Apply transformer encoder with causal masking and optional padding mask
        x = self.transformer(
            x, 
            mask=causal_mask, 
            src_key_padding_mask=src_key_padding_mask
        )
        
        # Project to vocabulary
        logits = self.lm_head(x)  # [B, T, vocab]
        
        return logits
