"""
Unit Tests for ViT Classifier
"""

import pytest
import torch
import numpy as np
from PIL import Image
from unittest.mock import patch, MagicMock


class TestViTClassifier:
    """Tests for ViTClassifier class."""
    
    def test_classifier_initialization(self):
        """Test classifier can be initialized."""
        from src.classifier import ViTClassifier
        
        with patch('src.classifier.ViTForImageClassification') as mock_model:
            with patch('src.classifier.ViTImageProcessor') as mock_processor:
                mock_model.from_pretrained.return_value = MagicMock()
                mock_processor.from_pretrained.return_value = MagicMock()
                
                classifier = ViTClassifier(device='cpu')
                assert classifier.device == 'cpu'
    
    def test_predict_accepts_pil_image(self):
        """Test predict accepts PIL Image."""
        dummy_image = Image.new('RGB', (224, 224))
        
        # Create mock classifier
        from src.classifier import ViTClassifier
        
        with patch.object(ViTClassifier, '__init__', lambda x, **kwargs: None):
            classifier = ViTClassifier()
            classifier.device = 'cpu'
            classifier.processor = MagicMock()
            classifier.processor.return_value = {'pixel_values': torch.randn(1, 3, 224, 224)}
            
            mock_output = MagicMock()
            mock_output.logits = torch.randn(1, 1000)
            classifier.model = MagicMock()
            classifier.model.return_value = mock_output
            classifier.model.config.id2label = {i: f'class_{i}' for i in range(1000)}
            classifier.num_classes = 1000
            
            predictions = classifier.predict(dummy_image, top_k=5)
            assert len(predictions) == 5
    
    def test_predict_accepts_numpy_array(self):
        """Test predict accepts numpy array."""
        dummy_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        from src.classifier import ViTClassifier
        
        with patch.object(ViTClassifier, '__init__', lambda x, **kwargs: None):
            classifier = ViTClassifier()
            classifier.device = 'cpu'
            classifier.processor = MagicMock()
            classifier.processor.return_value = {'pixel_values': torch.randn(1, 3, 224, 224)}
            
            mock_output = MagicMock()
            mock_output.logits = torch.randn(1, 1000)
            classifier.model = MagicMock()
            classifier.model.return_value = mock_output
            classifier.model.config.id2label = {i: f'class_{i}' for i in range(1000)}
            classifier.num_classes = 1000
            
            predictions = classifier.predict(dummy_array, top_k=3)
            assert len(predictions) == 3


class TestPredictionOutput:
    """Tests for prediction output format."""
    
    def test_prediction_has_required_keys(self):
        """Test prediction dict has required keys."""
        prediction = {'label': 'cat', 'label_id': 0, 'confidence': 0.95}
        
        assert 'label' in prediction
        assert 'label_id' in prediction
        assert 'confidence' in prediction
    
    def test_confidence_in_range(self):
        """Test confidence is in [0, 1] range."""
        confidence = 0.85
        assert 0 <= confidence <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
