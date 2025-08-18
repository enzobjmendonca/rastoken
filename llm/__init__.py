"""
Modern LLM-based forecasting tools for financial time series data.

This package implements a state-of-the-art transformer-based language model for financial 
market data forecasting with modern best practices. It provides a modular architecture 
with separate components for tokenization, dataset handling, transformer modeling, 
and high-level forecasting.

The package provides the following main components:
- ModelConfig: Configuration management for transformer models  
- PositionalEncoding: Sinusoidal positional encoding for better generalization
- MarketTokenizer: Converts market data into discrete tokens
- ReturnTokenDataset: PyTorch dataset for handling tokenized market data
- MarketTransformer: Modern transformer with GELU, pre-normalization, proper initialization
- LLMForecaster: High-level interface for training and using the model

Key improvements in this version:
- **Hybrid positional encoding**: Choose between sinusoidal or learnable
- GELU activation and pre-normalization for better training stability
- Proper parameter initialization following modern language model practices
- Support for attention masks and padding tokens
- Structured configuration management
- Dynamic sequence length handling

Examples:
    >>> from src.llm import LLMForecaster, ModelConfig
    
    >>> # Sinusoidal encoding (recommended for financial time series)
    >>> forecaster = LLMForecaster(vocab_size=128, d_model=256, position_encoding="sinusoidal")
    
    >>> # Learnable encoding (for experimentation)
    >>> forecaster = LLMForecaster(vocab_size=128, d_model=256, position_encoding="learnable")
    
    >>> # Or using ModelConfig directly
    >>> config = ModelConfig(vocab_size=128, d_model=256, position_encoding_type="sinusoidal")
    >>> forecaster.build_dataset(returns)
    >>> forecaster.train(epochs=10)
    >>> predictions = forecaster.fit(prompt, steps=10)
"""

from .tokenizer import MarketTokenizer
from .dataset import ReturnTokenDataset
from .transformer import (
    MarketTransformer, 
    ModelConfig, 
    SinusoidalPositionalEncoding, 
    LearnablePositionalEncoding,
    get_device
)
from .forecaster import LLMForecaster

# Updated exports with hybrid positional encoding components
__all__ = [
    'MarketTokenizer',
    'ReturnTokenDataset', 
    'MarketTransformer',
    'ModelConfig',
    'SinusoidalPositionalEncoding',
    'LearnablePositionalEncoding', 
    'LLMForecaster',
    'get_device'
]

# Version info
__version__ = "1.0.0"
__author__ = "finpie"
