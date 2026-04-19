import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load the image and split into R, G, B channels
img = np.array(Image.open('image2.jpg').convert('RGB'), dtype=float)
m, n, _ = img.shape

ch_r = img[:,:,0].clip(0, 255).astype(np.uint8)
ch_g = img[:,:,1].clip(0, 255).astype(np.uint8)
ch_b = img[:,:,2].clip(0, 255).astype(np.uint8)
zeros = np.zeros_like(ch_r)

# Run SVD on each channel separately — used for plots 2 and 3
def svd_ch(ch): return np.linalg.svd(ch.astype(float), full_matrices=False)

U_r, s_r, Vt_r = svd_ch(ch_r)
U_g, s_g, Vt_g = svd_ch(ch_g)
U_b, s_b, Vt_b = svd_ch(ch_b)

# PLOT 1: RGB decomposition — grayscale channels → color filtered → merged
fig = plt.figure(figsize=(11, 10))

# Row 1: each channel shown as grayscale
gray_titles = ['Red Channel', 'Green Channel', 'Blue Channel']
for i, (ch, title) in enumerate(zip([ch_r, ch_g, ch_b], gray_titles)):
    ax = fig.add_subplot(3, 3, i + 1)
    ax.imshow(ch, cmap='gray', vmin=0, vmax=255)
    ax.set_title(title, fontsize=11)
    ax.axis('off')

# Row 2: each channel with its color filter applied
filter_labels = ['Red Filter', 'Green Filter', 'Blue Filter']
filter_colors = ['red', 'green', 'blue']
colored_imgs = [
    np.stack([ch_r, zeros, zeros], axis=2),
    np.stack([zeros, ch_g, zeros], axis=2),
    np.stack([zeros, zeros, ch_b], axis=2),
]
for i, (c_img, label, color) in enumerate(zip(colored_imgs, filter_labels, filter_colors)):
    ax = fig.add_subplot(3, 3, i + 4)
    ax.imshow(c_img)
    ax.set_title(label, color=color, fontsize=11, fontweight='bold')
    ax.axis('off')

# Row 3: all three channels merged back into the original image
combined = np.stack([ch_r, ch_g, ch_b], axis=2)
ax = fig.add_subplot(3, 3, 8)
ax.imshow(combined)
ax.set_title('Reconstructed Image', fontsize=11)
ax.axis('off')

plt.tight_layout()
plt.savefig('plot1_color_compression.png', dpi=150)

# PLOT 2: Singular value decay per channel
# Shows how fast the singular values drop off for each color channel
plt.figure(figsize=(9, 4))
plt.semilogy(s_r[:150], color='red',   lw=1.5, label='Red')
plt.semilogy(s_g[:150], color='green', lw=1.5, label='Green')
plt.semilogy(s_b[:150], color='blue',  lw=1.5, label='Blue')
plt.xlabel('Singular value index'); plt.ylabel('Value (log scale)')
plt.title('Singular value decay per RGB channel')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('plot2_decay.png', dpi=150)

# PLOT 3: Cumulative energy per channel
# How much of each channel's total information is captured as rank increases
def energy(s): return np.cumsum(s**2) / np.sum(s**2) * 100

plt.figure(figsize=(9, 4))
plt.plot(energy(s_r)[:200], color='red',   lw=1.5, label='Red')
plt.plot(energy(s_g)[:200], color='green', lw=1.5, label='Green')
plt.plot(energy(s_b)[:200], color='blue',  lw=1.5, label='Blue')
plt.axhline(90, ls='--', color='gray', alpha=0.7, label='90%')
plt.xlabel('Rank k'); plt.ylabel('Energy captured (%)')
plt.title('Cumulative energy vs rank per RGB channel')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('plot3_energy.png', dpi=150)

# Print how much energy each channel captures at key ranks
print(f'Image size: {m} x {n}')
for k in [5, 20, 50, 100]:
    print(f'k={k}: R={energy(s_r)[k-1]:.1f}%  G={energy(s_g)[k-1]:.1f}%  B={energy(s_b)[k-1]:.1f}%')
