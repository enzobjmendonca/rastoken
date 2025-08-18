# RasToken: LLM-Based Financial Forecasting

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

A modern transformer-based language model for financial market forecasting that treats market returns as discrete tokens, enabling the application of state-of-the-art NLP techniques to financial time series prediction.

## 🚀 Overview

RasToken implements a cutting-edge approach to financial forecasting by:

- **Tokenizing continuous market data** into discrete sequences that transformers can process
- **Applying modern language model architectures** with causal attention for time series prediction
- **Supporting both sinusoidal and learnable positional encodings** for optimal performance
- **Providing a comprehensive training and evaluation framework** with detailed metrics
- **Offering flexible configuration** through YAML config files and programmatic APIs

### Key Features

✅ **Modern Transformer Architecture**
- GELU activation and pre-normalization for stable training
- Proper parameter initialization following LM best practices
- Support for attention masks and padding tokens
- Configurable positional encoding (sinusoidal vs learnable)

✅ **Advanced Market Data Tokenization**
- Multiple binning strategies: equal-width, quantile-based, volatility-scaled
- Zero-centered tokenization for improved model performance
- Robust handling of out-of-vocabulary tokens

✅ **Comprehensive Training Pipeline**
- Real-time training metrics and convergence analysis
- Gradient tracking and training stability monitoring
- Performance benchmarking against random baselines
- Advanced sampling techniques (temperature, top-k)

✅ **Production-Ready Features**
- Model saving/loading with complete state preservation
- GPU acceleration with automatic device detection
- Configurable architecture through YAML files
- Jupyter notebook examples for experimentation

## 📦 Installation

### Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ GPU memory for default configuration

### Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd rastoken
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Dependencies

```
torch==2.6.0+cu124     # PyTorch with CUDA support
numpy>=1.24             # Numerical computing
pandas>=2.0             # Data manipulation
pyyaml>=6.0             # Configuration files
matplotlib>=3.8         # Plotting and visualization
ipykernel>=6.25.2       # Jupyter notebook support
```

## 🏗️ Architecture

RasToken follows a modular architecture with clear separation of concerns:

```
llm/
├── __init__.py         # Package initialization and exports
├── tokenizer.py        # Market data tokenization utilities
├── dataset.py          # PyTorch dataset for tokenized sequences
├── transformer.py      # Modern transformer implementation
└── forecaster.py       # High-level training and prediction interface

data/
└── bova_prices.csv     # Example financial time series data

notebooks/
└── returns_as_tokens.ipynb  # Interactive examples and experiments

scripts/
└── generate_dummy.py   # Utility to generate synthetic data
```

### Core Components

#### 🎯 **MarketTokenizer**
Converts continuous market returns into discrete tokens using configurable binning strategies.

#### 🔄 **ReturnTokenDataset** 
PyTorch dataset that creates training sequences from tokenized market data.

#### 🧠 **MarketTransformer**
Modern causal transformer with:
- Flexible positional encoding (sinusoidal/learnable)
- GELU activation and pre-normalization
- Proper parameter initialization
- Support for variable-length sequences

#### 🎛️ **LLMForecaster**
High-level interface providing:
- End-to-end training pipeline
- Advanced forecasting with sampling controls
- Comprehensive metrics and analysis
- Model persistence and loading

## 💻 Quick Start

### Basic Usage

```python
import pandas as pd
from llm import LLMForecaster

# Load your financial data
data = pd.read_csv('data/bova_prices.csv', parse_dates=['time'])
returns = data['close'].pct_change().dropna()

# Initialize forecaster with sinusoidal encoding (recommended)
forecaster = LLMForecaster(
    seq_len=60,           # 60-step input sequences
    vocab_size=128,       # 128 discrete tokens
    d_model=256,          # 256-dimensional embeddings
    position_encoding="sinusoidal"  # Better for financial data
)

# Prepare data and train
forecaster.build_dataset(returns)
forecaster.train(epochs=10)

# Generate forecasts
recent_data = returns.tail(100)
forecast = forecaster.fit(recent_data, steps=10, temperature=1.2)
print(forecast)
```

### Model Persistence

```python
# Save trained model
forecaster.save_model("models/my_financial_model")

# Load for inference
forecaster = LLMForecaster.from_saved_model("models/my_financial_model.pth")
predictions = forecaster.fit(recent_data, steps=5)
```

## 📊 Examples and Notebooks

### Interactive Examples

Explore the `notebooks/returns_as_tokens.ipynb` for comprehensive examples including:

- **Positional Encoding Comparison**: Sinusoidal vs learnable encoding performance
- **Training Analysis**: Real-time metrics and convergence monitoring  
- **Forecasting Techniques**: Temperature scaling and top-k sampling
- **Model Evaluation**: Performance against random baselines

### Positional Encoding Selection

```python
# Sinusoidal encoding - recommended for financial data
forecaster_sin = LLMForecaster(position_encoding="sinusoidal")

# Learnable encoding - for experimentation
forecaster_learn = LLMForecaster(position_encoding="learnable")

# Compare performance
for name, model in [("Sinusoidal", forecaster_sin), ("Learnable", forecaster_learn)]:
    model.build_dataset(returns)
    model.train(epochs=5)
    summary = model.get_training_summary()
    print(f"{name}: Final loss = {summary['final_loss']:.4f}")
```

## 🔬 Advanced Features

### Training Analysis
```python
# Comprehensive training metrics
forecaster.train(epochs=10, track_metrics=True)
analysis = forecaster.analyze_training_metrics()

# Plot training curves
forecaster.plot_training_metrics(save_path="training_analysis.png")

# Export model information
info = forecaster.export_model_info("model_summary.txt")
```

### Sampling Controls
```python
# Conservative forecasting (temperature < 1.0)
conservative = forecaster.fit(data, steps=10, temperature=0.8)

# Diverse forecasting (temperature > 1.0)  
diverse = forecaster.fit(data, steps=10, temperature=1.5)

# Top-k sampling for controlled diversity
focused = forecaster.fit(data, steps=10, temperature=1.2, top_k=20)
```

### Tokenization Strategies
```python
# Equal-width binning
forecaster.build_dataset(returns, method='equal_width')

# Quantile-based binning (recommended)
forecaster.build_dataset(returns, method='equal_freq')

# With zero-centering (default)
forecaster.build_dataset(returns, zero_centered=True)
```

## 🧪 Data Generation

Generate synthetic data for testing:

```bash
python scripts/generate_dummy.py --out data/synthetic.csv --n 10000
```

## 📈 Performance Tips

### For Best Results:

1. **Use sinusoidal positional encoding** for financial time series
2. **Start with quantile-based tokenization** for balanced token distribution
3. **Monitor gradient norms** during training to detect instability
4. **Use temperature sampling** for more realistic forecasts
5. **Train for sufficient epochs** until convergence (watch loss plateaus)

### Hardware Optimization:

- **GPU**: RTX 3090 or better for default configuration
- **Memory**: 8GB+ GPU memory for batch_size=64
- **Storage**: SSD recommended for fast data loading

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Commit your changes: `git commit -am 'Add feature'`
5. Push to the branch: `git push origin feature-name`
6. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [PyTorch](https://pytorch.org/) for deep learning capabilities
- Inspired by modern transformer architectures from the NLP community
- Financial data processing techniques adapted from quantitative finance research

---

**Note**: This is a research tool for educational and experimental purposes. Not intended for production trading without proper validation and risk management.
