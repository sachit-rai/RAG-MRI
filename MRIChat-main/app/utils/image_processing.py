"""
Image preprocessing utilities for MRI analysis.
Handles transformations and anisotropic filtering.
"""

import torch
import numpy as np
from PIL import Image
from torchvision.transforms import v2
from scipy.ndimage import gaussian_filter
from typing import Union


class AnisotropicTransform:
    """
    Anisotropic diffusion filter for MRI image enhancement.
    Reduces noise while preserving edges.
    """
    
    def __init__(self, num_iter: int = 15, kappa: float = 50, gamma: float = 0.1):
        """
        Args:
            num_iter: Number of diffusion iterations
            kappa: Conduction coefficient (edge sensitivity)
            gamma: Rate of diffusion
        """
        self.num_iter = num_iter
        self.kappa = kappa
        self.gamma = gamma
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        Apply anisotropic diffusion to image tensor.
        
        Args:
            img: Input tensor of shape (C, H, W)
            
        Returns:
            Filtered tensor of same shape
        """
        if not isinstance(img, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor")
        
        # Convert to numpy for scipy processing
        img_np = img.cpu().numpy()
        
        # Apply diffusion to each channel
        filtered_channels = []
        for c in range(img_np.shape[0]):
            filtered = self._anisotropic_diffusion(
                img_np[c], 
                self.num_iter, 
                self.kappa, 
                self.gamma
            )
            filtered_channels.append(filtered)
        
        # Stack and convert back to tensor
        result = np.stack(filtered_channels, axis=0)
        return torch.from_numpy(result).to(img.device)
    
    @staticmethod
    def _anisotropic_diffusion(img: np.ndarray, num_iter: int, 
                               kappa: float, gamma: float) -> np.ndarray:
        """Core anisotropic diffusion algorithm."""
        img = img.astype(np.float32)
        
        for _ in range(num_iter):
            # Calculate gradients in four directions
            diff_n = np.roll(img, 1, axis=0) - img  # North
            diff_s = np.roll(img, -1, axis=0) - img  # South
            diff_e = np.roll(img, -1, axis=1) - img  # East
            diff_w = np.roll(img, 1, axis=1) - img   # West
            
            # Conduction coefficients (preserve edges)
            c_n = np.exp(-(diff_n / kappa) ** 2)
            c_s = np.exp(-(diff_s / kappa) ** 2)
            c_e = np.exp(-(diff_e / kappa) ** 2)
            c_w = np.exp(-(diff_w / kappa) ** 2)
            
            # Update image
            img += gamma * (c_n * diff_n + c_s * diff_s + 
                           c_e * diff_e + c_w * diff_w)
        
        return img


def get_inference_transform(input_size: int = 224) -> v2.Compose:
    """
    Get the standard inference transformation pipeline.
    This must match the training preprocessing exactly.
    
    Args:
        input_size: Target image size (height and width)
        
    Returns:
        Composed transformation pipeline
    """
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((input_size,224)),
        v2.Grayscale(num_output_channels=1),
        v2.ToDtype(torch.float32, scale=True),
        AnisotropicTransform(),
        v2.Normalize(mean=[0.5], std=[0.5])
    ])


def preprocess_image(image: Union[Image.Image, str], 
                    input_size: int = 224) -> torch.Tensor:
    """
    Preprocess a single image for model inference.
    
    Args:
        image: PIL Image or path to image file
        input_size: Target size for resizing
        
    Returns:
        Preprocessed image tensor of shape (1, 1, H, W)
    """
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif not isinstance(image, Image.Image):
        raise TypeError("Image must be PIL.Image or file path")
    
    transform = get_inference_transform(input_size)
    image_tensor = transform(image)
    
    # Add batch dimension
    return image_tensor.unsqueeze(0)


def validate_image(image_path: str) -> bool:
    """
    Validate that an image can be opened and processed.
    
    Args:
        image_path: Path to image file
        
    Returns:
        True if valid, False otherwise
    """
    try:
        img = Image.open(image_path)
        img.verify()
        return True
    except Exception:
        return False