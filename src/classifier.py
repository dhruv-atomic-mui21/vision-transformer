"""
Vision Transformer (ViT) Image Classifier
"""

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
from typing import List, Dict, Optional, Union
import numpy as np


class ViTClassifier:
    """
    Vision Transformer for image classification.
    
    Uses HuggingFace ViT with transfer learning support.
    """
    
    def __init__(
        self,
        model_name: str = 'google/vit-base-patch16-224',
        num_classes: Optional[int] = None,
        device: Optional[str] = None
    ):
        """
        Initialize ViT classifier.
        
        Args:
            model_name: HuggingFace model name
            num_classes: Number of output classes (None for pretrained)
            device: Device to use
        """
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        # Load processor and model
        self.processor = ViTImageProcessor.from_pretrained(model_name)
        
        if num_classes:
            self.model = ViTForImageClassification.from_pretrained(
                model_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        else:
            self.model = ViTForImageClassification.from_pretrained(model_name)
            
        self.model.to(self.device)
        self.num_classes = num_classes or self.model.config.num_labels
        
    def predict(
        self,
        image: Union[str, Image.Image, np.ndarray],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Classify image.
        
        Args:
            image: Image path, PIL Image, or numpy array
            top_k: Number of top predictions to return
            
        Returns:
            List of prediction dicts
        """
        # Load image
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image)
        else:
            img = image
            
        # Process
        inputs = self.processor(img, return_tensors='pt').to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            
        # Get top-k
        top_probs, top_indices = torch.topk(probs[0], k=min(top_k, self.num_classes))
        
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            label = self.model.config.id2label.get(idx.item(), str(idx.item()))
            predictions.append({
                'label': label,
                'label_id': idx.item(),
                'confidence': prob.item()
            })
            
        return predictions
    
    def train(
        self,
        train_loader,
        val_loader=None,
        epochs: int = 10,
        learning_rate: float = 1e-4
    ):
        """Fine-tune the model."""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            for batch in train_loader:
                images, labels = batch
                
                inputs = self.processor(images, return_tensors='pt').to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(**inputs)
                loss = criterion(outputs.logits, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
            
            if val_loader:
                val_acc = self.evaluate(val_loader)
                print(f"  Validation Accuracy: {val_acc:.2%}")
                
    def evaluate(self, data_loader) -> float:
        """Evaluate on dataset."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in data_loader:
                inputs = self.processor(images, return_tensors='pt').to(self.device)
                outputs = self.model(**inputs)
                preds = outputs.logits.argmax(-1)
                correct += (preds.cpu() == labels).sum().item()
                total += len(labels)
                
        return correct / total
    
    def visualize_attention(
        self,
        image: Union[str, Image.Image],
        head_idx: int = 0,
        layer_idx: int = -1,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Visualize attention maps.
        
        Args:
            image: Image path or PIL Image
            head_idx: Attention head index to visualize
            layer_idx: Layer index (-1 for last layer)
            save_path: Optional path to save visualization
            
        Returns:
            Attention map as numpy array
        """
        import matplotlib.pyplot as plt
        
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
        else:
            img = image
            
        inputs = self.processor(img, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
            
        # Get attention from specified layer
        attention = outputs.attentions[layer_idx]
        # Select specific head and average attention to CLS token
        attn_map = attention[0, head_idx, 0, 1:].cpu().numpy()  # Exclude CLS token
        
        # Reshape to grid
        grid_size = int(np.sqrt(len(attn_map)))
        attn_map = attn_map.reshape(grid_size, grid_size)
        
        if save_path:
            # Create visualization
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            
            # Original image
            axes[0].imshow(img)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # Attention map
            im = axes[1].imshow(attn_map, cmap='viridis')
            axes[1].set_title(f'Attention (Layer {layer_idx}, Head {head_idx})')
            axes[1].axis('off')
            plt.colorbar(im, ax=axes[1], fraction=0.046)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Attention visualization saved to: {save_path}")
        
        return attn_map
    
    def load_weights(self, path: str) -> None:
        """
        Load model weights from a checkpoint file.
        
        Args:
            path: Path to checkpoint file (.pt, .pth) or HuggingFace model directory
        """
        from pathlib import Path
        
        path_obj = Path(path)
        
        if path_obj.is_dir():
            # HuggingFace format directory
            self.model = ViTForImageClassification.from_pretrained(
                path,
                num_labels=self.num_classes,
                ignore_mismatched_sizes=True
            )
            self.processor = ViTImageProcessor.from_pretrained(path)
        elif path_obj.suffix in ['.pt', '.pth']:
            # PyTorch checkpoint file
            checkpoint = torch.load(path, map_location=self.device)
            
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                self.model.load_state_dict(checkpoint)
        else:
            raise ValueError(f"Unsupported checkpoint format: {path_obj.suffix}")
        
        self.model.to(self.device)
        print(f"Weights loaded from: {path}")
    
    def save(self, path: str):
        """Save model."""
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
        
    @classmethod
    def load(cls, path: str) -> 'ViTClassifier':
        """Load model."""
        return cls(model_name=path)


if __name__ == "__main__":
    print("Vision Transformer Classifier")
    print("=" * 40)
    
    classifier = ViTClassifier()
    print(f"Model loaded with {classifier.num_classes} classes")
    print("Ready for image classification!")

