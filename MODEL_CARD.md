# SoilVision U-Net v0.1 (unet.pt)
- Type: small U-Net (4 levels, 7.8 MB), semantic segmentation, PyTorch.
- Trained on: 200 artificial Voronoi cracks + 300 artificial soil textures drawn under real D-CRACKS crack patterns.
  NO real soil photographs. About 600 training steps on CPU, 128 px crops.
- Checked on fresh artificial images only: Dice 0.99 (Voronoi) and 0.97 (D-CRACKS patterns), versus 0.94 and 0.87
  for the classical method. These scores do NOT show accuracy on real soil.
- Single real photo (a published figure): finds the main cracks, also marks fine edges and the label letter.
- To improve: fine-tune on your own labelled photos with train_colab.ipynb (Stage 2).
