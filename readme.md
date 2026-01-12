## Mamba-SDA: Integrating State-Space Models with Spatial-Depth Attention for Multimodal Remote Sensing Scene Classification

## Abstract

Accurate multimodal remote sensing image classification plays a critical role in enhancing the accuracy of land cover mapping and the capability of dynamic environmental monitoring. Although existing methods have their respective strengths, they still face significant challenges: methods represented by the Vision Transformer suffer from the quadratic computational complexity of their self-attention mechanism, leading to substantial computational and memory overhead when processing high-resolution remote sensing imagery; while emerging methods based on the Mamba architecture, despite their efficiency advantage of linear time complexity, are severely limited by their inherent unidirectional scanning mechanism in capturing complex bidirectional interactions among multi-source heterogeneous data, thereby constraining the realization of deep cross-modal fusion. To overcome these limitations, we propose Mamba-SDA, a novel hybrid encoder-decoder architecture that synergistically integrates bidirectional Mamba state-space models for long-range dependency modeling with multi-axis attention mechanisms for feature interaction within a unified framework. The model achieves deep fusion and alignment of complementary features across spectral, spatial, and channel dimensions through its core component, the Multi-Axis Attention Mamba (MAAM) module, and enhances its perception of multi-scale spatial context via the Spatial-Depth Attention (SDA) module, which leverages the synergy between local window attention and large-kernel convolutional attention. Comprehensive evaluations on multiple multimodal benchmark datasets, including Muufl, University of Houston, and Augsburg, demonstrate that Mamba-SDA achieves superior performance compared to existing baseline methods, with overall accuracy (OA) reaching 96.51%, 99.91%, and 97.84%, respectively. The robustness and generalization capability of the model are further validated through cross-domain testing on the Botswana hyperspectral dataset and the SF-RS2 fully polarimetric SAR dataset, demonstrating consistent high performance across heterogeneous data modalities. 

## Requirements:

- Python 3.7
- PyTorch >= 1.12.1

## Usage:

python main.py

