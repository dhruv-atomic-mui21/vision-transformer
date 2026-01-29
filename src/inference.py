"""
Inference Utilities for Vision Transformer
"""

import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from typing import Union, List, Dict, Optional
import numpy as np
from torchvision import transforms


class InferenceEngine:
    """Efficient inference engine for Vision Transformer."""
    
    def __init__(self, model, processor=None, class_names=None, device=None, image_size=224):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()
        self.processor = processor
        self.class_names = class_names
        self.image_size = image_size
        
        if self.processor is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
    def preprocess(self, image: Union[str, Path, Image.Image, np.ndarray]) -> torch.Tensor:
        """Preprocess single image."""
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image)
        else:
            img = image.convert('RGB')
        
        if self.processor is not None:
            inputs = self.processor(img, return_tensors='pt')
            return inputs['pixel_values']
        return self.transform(img).unsqueeze(0)
    
    @torch.no_grad()
    def predict(self, image, top_k: int = 5) -> List[Dict]:
        """Predict single image."""
        inputs = self.preprocess(image).to(self.device)
        outputs = self.model(inputs)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        if hasattr(logits, 'logits'):
            logits = logits.logits
        
        probs = F.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs[0], k=min(top_k, probs.shape[-1]))
        
        predictions = []
        for prob, idx in zip(top_probs.cpu(), top_indices.cpu()):
            pred = {'class_id': idx.item(), 'probability': prob.item()}
            if self.class_names and idx.item() < len(self.class_names):
                pred['class_name'] = self.class_names[idx.item()]
            predictions.append(pred)
        return predictions
    
    @torch.no_grad()
    def predict_batch(self, images: List, top_k: int = 5) -> List[List[Dict]]:
        """Predict batch of images."""
        tensors = [self.preprocess(img) for img in images]
        inputs = torch.cat(tensors, dim=0).to(self.device)
        outputs = self.model(inputs)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        if hasattr(logits, 'logits'):
            logits = logits.logits
        
        probs = F.softmax(logits, dim=-1)
        all_predictions = []
        
        for i in range(len(images)):
            top_probs, top_indices = torch.topk(probs[i], k=min(top_k, probs.shape[-1]))
            predictions = []
            for prob, idx in zip(top_probs.cpu(), top_indices.cpu()):
                pred = {'class_id': idx.item(), 'probability': prob.item()}
                if self.class_names and idx.item() < len(self.class_names):
                    pred['class_name'] = self.class_names[idx.item()]
                predictions.append(pred)
            all_predictions.append(predictions)
        return all_predictions


if __name__ == "__main__":
    print("Inference Utilities for Vision Transformer")
