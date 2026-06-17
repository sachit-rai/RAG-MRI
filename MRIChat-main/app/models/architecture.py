"""
Neural network architecture definitions.
Contains CBAM modules and ResNet18 with CBAM integration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.resnet import BasicBlock


class ChannelAttention(nn.Module):
    """Channel Attention Module for CBAM."""
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    """Spatial Attention Module for CBAM."""
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(combined))
        return x * attention


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class BasicBlockWithCBAM(nn.Module):
    """ResNet Basic Block with integrated CBAM attention."""
    
    expansion = 1
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, 
                 downsample: nn.Module = None):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.cbam = CBAM(out_channels)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Apply CBAM attention
        out = self.cbam(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


def create_pretrained_resnet18_with_cbam(num_classes: int) -> nn.Module:
    """
    Create a ResNet18 model with CBAM modules, initialized with ImageNet weights.
    Modified for single-channel (grayscale) input.
    
    Args:
        num_classes: Number of output classes for classification
        
    Returns:
        ResNet18 model with CBAM attention modules
    """
    # Load pre-trained ResNet18
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    
    # Replace BasicBlocks with BasicBlockWithCBAM in each layer
    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer = getattr(model, layer_name)
        new_blocks = []
        
        for block in layer:
            if isinstance(block, BasicBlock):
                # Create new block with CBAM
                new_block = BasicBlockWithCBAM(
                    block.conv1.in_channels,
                    block.conv1.out_channels,
                    block.stride,
                    block.downsample
                )
                
                # Transfer weights from pre-trained block
                new_block.conv1.load_state_dict(block.conv1.state_dict())
                new_block.bn1.load_state_dict(block.bn1.state_dict())
                new_block.conv2.load_state_dict(block.conv2.state_dict())
                new_block.bn2.load_state_dict(block.bn2.state_dict())
                
                if new_block.downsample is not None:
                    new_block.downsample.load_state_dict(block.downsample.state_dict())
                
                new_blocks.append(new_block)
        
        setattr(model, layer_name, nn.Sequential(*new_blocks))
    
    # Modify first conv layer for single-channel input (grayscale MRI)
    original_conv1 = model.conv1
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    
    with torch.no_grad():
        # Average RGB weights to single channel
        model.conv1.weight.data = original_conv1.weight.data.mean(dim=1, keepdim=True)
    
    # Freeze all layers except final classification layer
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace final fully connected layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model