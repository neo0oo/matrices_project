# RGB Image Decomposition with SVD

This project breaks down a color image into its Red, Green, and Blue channels and analyzes each one using Singular Value Decomposition (SVD).

## What it does

**Plot 1 — RGB Decomposition (`plot1_color_compression.png`)**  
Splits the image into its 3 color channels. Shows each channel as grayscale, then with its color filter applied, then merges them back into the original image.

**Plot 2 — Singular Value Decay (`plot2_decay.png`)**  
Shows how quickly the singular values drop off for each channel. A steep drop means the channel can be represented with fewer components.

**Plot 3 — Cumulative Energy (`plot3_energy.png`)**  
Shows how much of each channel's total information is captured as you increase the rank. The dashed line marks the 90% threshold.

## Requirements

```
numpy
matplotlib
Pillow
```

Install with:
```
pip install numpy matplotlib Pillow
```

## How to run

1. Place your image in the same folder and name it the same as in the code.
2. Run the script:
```
python matrices_project.py
```
3. The 3 plots will be saved as PNG files in the same folder

## Output files

| File | Description |
|------|-------------|
| `plot1_color_compression.png` | RGB channel decomposition diagram |
| `plot2_decay.png` | Singular value decay per channel |
| `plot3_energy.png` | Cumulative energy vs rank per channel |
