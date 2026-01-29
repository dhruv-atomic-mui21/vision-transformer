# 📓 Vision Transformer Notebook Prompts

This document contains comprehensive prompts for creating Jupyter/Colab notebooks to develop custom Vision Transformer models.

---

## 1. Training Vision Transformer on Custom Dataset

### Role
You are an expert deep learning engineer specializing in Vision Transformers and image classification. You have extensive experience with PyTorch, HuggingFace Transformers, and transfer learning techniques.

### Task
Create a complete Jupyter notebook that demonstrates how to train a Vision Transformer model on a custom image classification dataset. The notebook should be production-ready and follow best practices.

### Data
- Use a publicly available dataset like CIFAR-10/CIFAR-100 or provide instructions for using custom folder-based datasets
- Dataset structure: `data/train/{class_name}/images` and `data/val/{class_name}/images`
- Support for common image formats (jpg, png, bmp)

### Instructions
1. **Environment Setup**
   - Install required packages (torch, transformers, albumentations)
   - Check GPU availability and setup device
   - Set random seeds for reproducibility

2. **Data Loading**
   - Implement custom Dataset class using `ImageDataset` from `src/data_loader.py`
   - Create train and validation data loaders
   - Visualize sample images with labels
   - Apply data augmentation (RandomResizedCrop, HorizontalFlip, ColorJitter)

3. **Model Setup**
   - Load pretrained ViT from HuggingFace or use custom `VisionTransformer` from `src/model.py`
   - Modify classification head for custom number of classes
   - Print model architecture and parameter count

4. **Training Loop**
   - Implement training with mixed precision (AMP)
   - Use AdamW optimizer with cosine annealing scheduler
   - Include label smoothing and gradient clipping
   - Log training/validation loss and accuracy
   - Save best checkpoint based on validation accuracy

5. **Evaluation**
   - Plot training curves (loss, accuracy)
   - Generate confusion matrix
   - Calculate per-class precision, recall, F1-score
   - Visualize correctly and incorrectly classified samples

6. **Model Export**
   - Save trained model
   - Export to ONNX format using `src/export.py`

### Context
- This notebook is for the Vision Transformer project in `portfolio-projects/computer-vision/vision-transformer`
- Use modules from `src/` directory: `classifier.py`, `model.py`, `data_loader.py`, `train.py`, `config.py`
- Target audience: ML practitioners learning Vision Transformers

---

## 2. Building Vision Transformer from Scratch

### Role
You are a research scientist who deeply understands the transformer architecture. You can explain complex concepts clearly while implementing them from first principles.

### Task
Create an educational notebook that builds Vision Transformer architecture step-by-step from scratch, explaining each component thoroughly with visualizations.

### Data
- Use small synthetic images for testing components
- Final demonstration on CIFAR-10 or similar small dataset

### Instructions
1. **Introduction**
   - Explain the motivation behind Vision Transformers
   - Compare with CNNs (inductive biases, global receptive field)
   - Include architecture diagram

2. **Patch Embedding**
   - Visual explanation of image patching (show patches on real image)
   - Implement `PatchEmbedding` class
   - Demonstrate input/output shapes with examples
   - Show that Conv2d with kernel=patch_size is equivalent to linear projection

3. **Position Embeddings**
   - Explain why position information is needed
   - Implement learnable position embeddings
   - Visualize position embedding similarity patterns

4. **Multi-Head Self-Attention**
   - Step-by-step attention calculation with visuals
   - Implement `MultiHeadSelfAttention` class
   - Visualize attention weights on sample image
   - Explain the role of multiple heads

5. **Transformer Block**
   - Layer normalization (Pre-LN vs Post-LN)
   - MLP/FFN with GELU activation
   - Residual connections
   - Implement `TransformerBlock` class

6. **Complete Vision Transformer**
   - Assemble all components into `VisionTransformer`
   - Add CLS token for classification
   - Implement classification head
   - Compare parameter count with ResNet

7. **Training and Results**
   - Train on small dataset
   - Compare with pretrained model
   - Discuss when to use custom vs pretrained

### Context
- Reference `src/model.py` for the complete implementation
- Make it educational with many visualizations and code comments
- Each section should be self-contained and runnable

---

## 3. Attention Visualization and Interpretability

### Role
You are an AI interpretability researcher focused on understanding how vision models make decisions. You specialize in attention visualization techniques.

### Task
Create a notebook demonstrating various techniques to visualize and interpret Vision Transformer attention patterns.

### Data
- Sample images from ImageNet or custom images
- Include diverse categories (animals, objects, scenes)

### Instructions
1. **Setup**
   - Load pretrained ViT model
   - Prepare sample images
   - Extract attention weights

2. **Basic Attention Visualization**
   - Visualize attention from CLS token to patches
   - Show attention for each head separately
   - Average attention across heads
   - Use `AttentionVisualizer` from `src/attention.py`

3. **Attention Rollout**
   - Explain attention rollout algorithm
   - Implement attention rollout across layers
   - Compare with single-layer attention
   - Show how information flows through network

4. **Attention by Layer**
   - Visualize attention at different depths
   - Early layers vs late layers patterns
   - Create animation of attention through layers

5. **Head Analysis**
   - Different heads focus on different features
   - Identify heads that focus on:
     - Object boundaries
     - Texture patterns
     - Semantic regions

6. **Gradient-based Attention**
   - Attention * Gradient for class-specific visualization
   - Compare with Grad-CAM from CNNs
   - Show what the model focuses on for specific classes

7. **Interactive Visualization**
   - Create interactive widget to explore attention
   - Allow selecting different heads and layers
   - Side-by-side comparison with original image

### Context
- Use `src/attention.py` for visualization utilities
- Make visualizations publication-quality
- Include interpretations of what the model learned

---

## 4. Fine-tuning ViT for Domain-Specific Tasks

### Role
You are a transfer learning specialist who helps practitioners adapt pretrained models to their specific use cases with limited data.

### Task
Create a notebook showing best practices for fine-tuning Vision Transformers on domain-specific datasets with various strategies.

### Data
- Medical imaging (skin lesions, X-rays) or custom domain
- Assume limited labeled data (100-1000 samples per class)

### Instructions
1. **Dataset Preparation**
   - Load domain-specific dataset
   - Analyze class distribution (handle imbalance)
   - Split into train/val/test
   - Domain-specific augmentations

2. **Fine-tuning Strategies**
   - **Full fine-tuning**: Train all layers
   - **Linear probing**: Freeze backbone, train head only
   - **Gradual unfreezing**: Unfreeze layers progressively
   - **BitFit**: Train bias terms only
   
   Compare each strategy with metrics

3. **Hyperparameter Optimization**
   - Learning rate finder
   - Optimal batch size for limited GPU memory
   - Weight decay and regularization
   - Data augmentation strength

4. **Handling Small Datasets**
   - Heavy augmentation strategies
   - Label smoothing
   - Mixup and CutMix
   - Test-time augmentation (TTA)

5. **Model Selection**
   - Compare ViT variants (Tiny, Small, Base)
   - Pre-training dataset impact (ImageNet-1K vs 21K)
   - DeiT vs standard ViT

6. **Evaluation**
   - Per-class performance analysis
   - Confusion matrix interpretation
   - Error analysis with attention visualization
   - Confidence calibration

7. **Deployment Considerations**
   - Model size vs accuracy trade-off
   - Inference speed comparison
   - ONNX export for production

### Context
- Use `src/classifier.py` for pretrained model loading
- Use `src/train.py` for training utilities
- Focus on practical tips for real-world applications

---

## 5. Multi-GPU Training and Scaling

### Role
You are a distributed systems engineer specialized in scaling deep learning training across multiple GPUs and nodes.

### Task
Create a notebook demonstrating how to efficiently train Vision Transformers at scale using multiple GPUs.

### Data
- Large-scale dataset (ImageNet or similar)
- Instructions for custom large datasets

### Instructions
1. **Environment Setup**
   - Check multi-GPU availability
   - Install and configure Accelerate library
   - Explain DDP vs DataParallel

2. **Data Loading Optimization**
   - Efficient data loading with multiple workers
   - Prefetching and caching strategies
   - Distributed data sampler

3. **Accelerate Integration**
   - Initialize accelerator
   - Prepare model, optimizer, dataloaders
   - Automatic mixed precision

4. **Training at Scale**
   - Gradient accumulation for large effective batch size
   - Learning rate scaling rules
   - Gradient checkpointing to save memory

5. **Monitoring and Logging**
   - Weights & Biases integration
   - TensorBoard logging
   - Track per-GPU statistics

6. **Checkpointing**
   - Save and resume distributed training
   - Model sharding for large models
   - Best practices for fault tolerance

7. **Performance Profiling**
   - Identify bottlenecks
   - GPU utilization monitoring
   - Memory optimization

### Context
- Use `src/train.py` as base, extend for distributed training
- Provide Colab/Kaggle notebook with simulated multi-GPU
- Include tips for cloud GPU clusters

---

## Quick Reference: Notebook Structure Template

```
1. Title and Description
2. Table of Contents
3. Environment Setup (imports, device setup)
4. Configuration (hyperparameters as variables)
5. Data Loading and Exploration
6. Model Definition/Loading
7. Training Loop
8. Evaluation and Visualization
9. Save/Export Results
10. Conclusions and Next Steps
```

## Best Practices for All Notebooks

- Include Google Colab badge for easy access
- Add `!pip install` cells at the beginning
- Use markdown cells to explain each section
- Include expected outputs for verification
- Add error handling for common issues
- Test on both CPU and GPU
- Keep code modular and reusable
