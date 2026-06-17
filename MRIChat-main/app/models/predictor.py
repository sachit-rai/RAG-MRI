import json
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image

from app.config import settings
from app.models.architecture import create_pretrained_resnet18_with_cbam
from app.utils.image_processing import preprocess_image


class TumorPredictor:
    """
    Brain tumor classification predictor.
    Manages model loading, inference, and result formatting.
    """
    
    def __init__(self, model_path: Path = None, class_names_path: Path = None, 
                     device: str = None):
        """
        Initialize predictor with model and class names.
        """
        self.model_path = model_path or settings.MODEL_PATH
        self.class_names_path = class_names_path or settings.CLASS_NAMES_PATH
        self.device = device or settings.DEVICE
        
        # Validate paths
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.model_path}")
        if not self.class_names_path.exists():
            raise FileNotFoundError(f"Class names not found: {self.class_names_path}")
        
        # Load class names (Expecting a JSON list/array now for easy indexing)
        with open(self.class_names_path, 'r') as f:
            self.class_names = json.load(f)
        
        self.num_classes = len(self.class_names)
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load model architecture and trained weights, applying key correction."""
        print(f"Loading model from {self.model_path}")
        
        # Instantiate model architecture (handles 1-channel conversion internally)
        self.model = create_pretrained_resnet18_with_cbam(
            num_classes=self.num_classes
        )
        
        # Load trained weights
        state_dict = torch.load(
            self.model_path, 
            map_location=self.device,
            weights_only=True
        )
        
        # --- KEY ADAPTATION (Safeguard for CBAM naming difference) ---
        new_state_dict = {}
        for k, v in state_dict.items():
            # Check for the expected name change from original training/saving
            if 'cbam.spatial_attention.conv1.weight' in k:
                # Rename key to the standard 'conv.weight' if necessary
                new_key = k.replace('.conv1.weight', '.conv.weight')
                new_state_dict[new_key] = v
            else:
                new_state_dict[k] = v
        # --- END OF KEY ADAPTATION ---
        
        # Load the corrected state dictionary
        self.model.load_state_dict(new_state_dict)
        
        # Move to device and set to eval mode
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded successfully on {self.device}")
    
    def predict(self, image_path: str) -> Dict[str, any]:
        """
        Predict tumor type from MRI image.
        """
        # Preprocess image
        image_tensor = preprocess_image(image_path, settings.INPUT_SIZE)
        image_tensor = image_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = F.softmax(output, dim=1)
        
        # Get all class probabilities
        probs = probabilities[0].cpu().numpy()
        all_probs = {
            self.class_names[i]: float(probs[i]) 
            for i in range(self.num_classes)
        }
        
        # Get top prediction
        confidence, predicted_idx = torch.max(probabilities, 1)
        predicted_class = self.class_names[predicted_idx.item()]
        
        # Get top 3 predictions
        top_3_indices = torch.topk(probabilities, k=min(3, self.num_classes), dim=1)
        top_3_predictions = [
            (self.class_names[idx.item()], float(prob.item()))
            for idx, prob in zip(top_3_indices.indices[0], top_3_indices.values[0])
        ]
        
        return {
            "predicted_class": predicted_class,
            "confidence": float(confidence.item()),
            "all_probabilities": all_probs,
            "top_3_predictions": top_3_predictions
        }
    
    # ... predict_batch, get_class_names, format_prediction_summary methods remain unchanged ...
    def predict_batch(self, image_paths: List[str]) -> List[Dict[str, any]]:
        """
        Predict tumor types for multiple images.
        
        Args:
            image_paths: List of paths to MRI images
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                results.append(result)
            except Exception as e:
                results.append({
                    "error": str(e),
                    "image_path": image_path
                })
        return results
    
    def get_class_names(self) -> List[str]:
        """Get list of all class names."""
        return self.class_names.copy()
    
    def format_prediction_summary(self, prediction: Dict[str, any]) -> str:
        """
        Format prediction results as human-readable text.
        
        Args:
            prediction: Prediction dictionary from predict()
            
        Returns:
            Formatted string summary
        """
        summary = f"Predicted Tumor Type: {prediction['predicted_class']}\n"
        summary += f"Confidence: {prediction['confidence']:.2%}\n\n"
        summary += "Top 3 Predictions:\n"
        
        for i, (class_name, prob) in enumerate(prediction['top_3_predictions'], 1):
            summary += f"{i}. {class_name}: {prob:.2%}\n"
        
        return summary


# Global predictor instance (singleton pattern)
_predictor_instance = None


def get_predictor() -> TumorPredictor:
    """
    Get or create global predictor instance.
    Uses singleton pattern to avoid reloading model.
    
    Returns:
        TumorPredictor instance
    """
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = TumorPredictor()
    return _predictor_instance