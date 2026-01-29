# 🔬 Vision Transformer (ViT) Image Classification

State-of-the-art image classification using Vision Transformers with transfer learning, attention visualization, and production-ready deployment.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🌟 Features

- ✅ **Vision Transformer from scratch** - Complete implementation with all components
- ✅ **Pretrained models** - Transfer learning via HuggingFace ViT
- ✅ **Multiple variants** - ViT-Tiny, Small, Base, Large, and Huge (ViT-H/14)
- ✅ **Fine-tuning** - Custom dataset training with augmentation
- ✅ **Attention visualization** - Visual interpretation of model decisions
- ✅ **Multi-GPU training** - DistributedDataParallel (DDP) support
- ✅ **Mixed precision** - Automatic Mixed Precision (AMP) for faster training
- ✅ **Model export** - ONNX and TorchScript with validation
- ✅ **REST API** - FastAPI server for deployment

## 📁 Project Structure

```
vision-transformer/
├── api/                    # FastAPI REST server
│   ├── main.py            # API endpoints
│   └── schemas.py         # Pydantic models
├── data/                   # Custom datasets (gitignored)
├── models/                 # Saved checkpoints (gitignored)
├── notebooks/              # Jupyter notebook prompts
├── src/                    # Core implementation
│   ├── attention.py       # Attention visualization
│   ├── classifier.py      # Main ViTClassifier API
│   ├── config.py          # Configuration management
│   ├── data_loader.py     # Dataset and data loading
│   ├── distributed.py     # Multi-GPU DDP training
│   ├── export.py          # ONNX/TorchScript export
│   ├── inference.py       # Inference utilities
│   ├── model.py           # ViT architecture from scratch
│   └── train.py           # Training pipeline
├── tests/                  # Unit tests
├── main.py                 # CLI entry point
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vision-transformer.git
cd vision-transformer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from src.classifier import ViTClassifier

# Initialize with pretrained ImageNet weights
classifier = ViTClassifier()

# Classify an image
predictions = classifier.predict("path/to/image.jpg", top_k=5)
for pred in predictions:
    print(f"{pred['label']}: {pred['confidence']:.2%}")
```

### Custom Dataset Training

```python
from src.classifier import ViTClassifier
from src.data_loader import create_data_loaders

# Create data loaders
loaders = create_data_loaders(
    train_dir="data/train",
    val_dir="data/val",
    batch_size=32,
    image_size=224
)

# Initialize for custom classes
classifier = ViTClassifier(num_classes=10)

# Fine-tune
classifier.train(
    train_loader=loaders['train'],
    val_loader=loaders['val'],
    epochs=10,
    learning_rate=1e-4
)

# Save model
classifier.save("models/my_classifier")
```

### Using Custom ViT Architecture

```python
from src.model import create_vit_base, create_vit_huge, load_pretrained_weights

# Create ViT-Base from scratch
model = create_vit_base(num_classes=10)

# Or ViT-Huge for maximum performance
model = create_vit_huge(num_classes=10)

# Load pretrained weights (backbone only)
model = load_pretrained_weights(model, "google/vit-base-patch16-224")
```

## 🎯 Training

### Single GPU Training

```bash
python main.py train \
    --data-dir data \
    --num-classes 10 \
    --epochs 100 \
    --batch-size 32 \
    --lr 1e-4
```

### Multi-GPU Training (DDP)

```python
from src.distributed import setup_distributed, DistributedTrainer, cleanup_distributed
from src.model import create_vit_base
from src.data_loader import ImageDataset

def train_worker(rank, world_size, epochs):
    setup_distributed(rank, world_size)
    
    model = create_vit_base(num_classes=10)
    dataset = ImageDataset("data/train")
    
    trainer = DistributedTrainer(
        model=model,
        rank=rank,
        world_size=world_size,
        train_dataset=dataset,
        batch_size=32
    )
    
    trainer.train(epochs=epochs)
    cleanup_distributed()

# Launch on 4 GPUs
import torch.multiprocessing as mp
mp.spawn(train_worker, args=(4, 100), nprocs=4)
```

## 🔍 Attention Visualization

```python
from src.classifier import ViTClassifier

classifier = ViTClassifier()

# Visualize and save attention map
attn_map = classifier.visualize_attention(
    image="path/to/image.jpg",
    head_idx=0,
    layer_idx=-1,  # Last layer
    save_path="attention_map.png"
)
```

## 📦 Model Export

### ONNX Export

```python
from src.model import create_vit_base
from src.export import export_to_onnx, validate_onnx_export

model = create_vit_base(num_classes=10)

# Export to ONNX
export_to_onnx(model, "models/vit_base.onnx", dynamic_batch=True)

# Validate export
report = validate_onnx_export(model, "models/vit_base.onnx")
print(f"Validation passed: {report['passed']}")
```

### TorchScript Export

```python
from src.export import export_to_torchscript

export_to_torchscript(model, "models/vit_base.pt", method="trace")
```

## 🌐 REST API

### Start Server

```bash
# Using CLI
python main.py serve --port 8000

# Or directly with uvicorn
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/predict` | POST | Classify image |
| `/attention` | POST | Get attention visualization |

### Example Requests

```bash
# Health check
curl http://localhost:8000/health

# Predict
curl -X POST "http://localhost:8000/predict" \
    -F "file=@image.jpg" \
    -F "top_k=5"

# Attention visualization
curl -X POST "http://localhost:8000/attention" \
    -F "file=@image.jpg" \
    -F "head_idx=0" \
    -F "layer_idx=-1"
```

## 📊 Model Performance

| Model | ImageNet Top-1 | Parameters | Image Size |
|-------|----------------|------------|------------|
| ViT-Tiny | ~72% | 5.7M | 224×224 |
| ViT-Small | ~78% | 22M | 224×224 |
| ViT-B/16 | 84.0% | 86M | 224×224 |
| ViT-L/16 | 85.3% | 307M | 224×224 |
| ViT-H/14 | 88.6% | 632M | 224×224 |

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_model.py -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

## 📝 Configuration

Configuration is managed through dataclasses:

```python
from src.config import Config, ModelConfig, TrainConfig

# Create custom configuration
config = Config(
    model=ModelConfig.vit_base(num_classes=10),
    train=TrainConfig(
        epochs=100,
        batch_size=32,
        learning_rate=1e-4,
        use_amp=True
    )
)

# Save/load configuration
config.save("config.json")
loaded_config = Config.load("config.json")
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) - Original ViT paper
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) - Pretrained models
- [PyTorch](https://pytorch.org/) - Deep learning framework
