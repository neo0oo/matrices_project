import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load the image and convert it to a 3D array of shape (height, width, 3) — one layer per color channel
img = np.array(Image.open('image1.jpg').convert('RGB'), dtype=float)
m, n, _ = img.shape

# Run SVD on a single channel — breaks the matrix into U, s, Vt
# U and Vt are rotation matrices, s holds the singular values (how important each component is)
def svd_ch(ch): return np.linalg.svd(ch, full_matrices=False)

# Apply SVD separately to the red, green, and blue channels
U_r, s_r, Vt_r = svd_ch(img[:,:,0])
U_g, s_g, Vt_g = svd_ch(img[:,:,1])
U_b, s_b, Vt_b = svd_ch(img[:,:,2])

# Reconstruct a channel using only the top k singular values — more k = more detail, bigger file
# U[:,:k] @ diag(s[:k]) @ Vt[:k,:] is the low-rank approximation: A ≈ U * S * Vt
# clip keeps pixel values in valid 0-255 range
def recon(U, s, Vt, k):
    return np.clip(U[:,:k] @ np.diag(s[:k]) @ Vt[:k,:], 0, 255)

# Reconstruct all 3 channels at rank k and stack them back into a color image
def recon_color(k):
    R = recon(U_r, s_r, Vt_r, k)
    G = recon(U_g, s_g, Vt_g, k)
    B = recon(U_b, s_b, Vt_b, k)
    return np.stack([R, G, B], axis=2).astype(np.uint8)

# PLOT 1: Multi-spectral composite diagram
# Shows each channel as grayscale, then with its color filter applied, then all merged
ch_r = img[:,:,0].clip(0, 255).astype(np.uint8)
ch_g = img[:,:,1].clip(0, 255).astype(np.uint8)
ch_b = img[:,:,2].clip(0, 255).astype(np.uint8)
zeros = np.zeros_like(ch_r)

fig = plt.figure(figsize=(11, 10))

# Row 1: grayscale channels
gray_titles = ['Channel 1\n(VIS)', 'Channel 2\n(SW/IR)', 'Channel 4\n(IR)']
for i, (ch, title) in enumerate(zip([ch_r, ch_g, ch_b], gray_titles)):
    ax = fig.add_subplot(3, 3, i + 1)
    ax.imshow(ch, cmap='gray', vmin=0, vmax=255)
    ax.set_title(title, fontsize=11)
    ax.axis('off')

# Row 2: each channel with its color filter applied
filter_labels = ['Red Filter', 'Green Filter', 'Blue Filter']
filter_colors = ['red', 'green', 'blue']
colored_imgs = [
    np.stack([ch_r, zeros, zeros], axis=2),   # red channel only
    np.stack([zeros, ch_g, zeros], axis=2),   # green channel only
    np.stack([zeros, zeros, ch_b], axis=2),   # blue channel only
]
for i, (c_img, label, color) in enumerate(zip(colored_imgs, filter_labels, filter_colors)):
    ax = fig.add_subplot(3, 3, i + 4)
    ax.imshow(c_img)
    ax.set_title(label, color=color, fontsize=11, fontweight='bold')
    ax.axis('off')

# Row 3: all three channels merged into the final multi-spectral image (centered)
combined = np.stack([ch_r, ch_g, ch_b], axis=2)
ax = fig.add_subplot(3, 3, 8)
ax.imshow(combined)
ax.set_title('Multi-spectral Image', fontsize=11)
ax.axis('off')

plt.tight_layout()
plt.savefig('plot1_color_compression.png', dpi=150)

# PLOT 2: Singular value decay per channel
# Shows how fast the singular values drop off — a steep drop means fewer components needed to represent the image
plt.figure(figsize=(9, 4))
plt.semilogy(s_r[:150], color='red',   lw=1.5, label='Red')
plt.semilogy(s_g[:150], color='green', lw=1.5, label='Green')
plt.semilogy(s_b[:150], color='blue',  lw=1.5, label='Blue')
plt.xlabel('Singular value index'); plt.ylabel('Value (log scale)')
plt.title('Singular value decay per channel')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('plot2_decay.png', dpi=150)

# PLOT 3: Cumulative energy per channel
# Energy = how much of the image's total "information" is captured by the first k singular values
# Computed as cumulative sum of s^2 (variance) divided by total — gives a percentage
def energy(s): return np.cumsum(s**2) / np.sum(s**2) * 100

plt.figure(figsize=(9, 4))
plt.plot(energy(s_r)[:200], color='red',   lw=1.5, label='Red')
plt.plot(energy(s_g)[:200], color='green', lw=1.5, label='Green')
plt.plot(energy(s_b)[:200], color='blue',  lw=1.5, label='Blue')
plt.axhline(90, ls='--', color='gray', alpha=0.7, label='90%')  # reference line at 90% energy
plt.xlabel('Rank k'); plt.ylabel('Energy captured (%)')
plt.title('Cumulative energy vs rank per channel')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('plot3_energy.png', dpi=150)

# Print compression ratio and how much energy each channel captures at different ranks
print(f'Image size: {m} x {n}')
for k in [5, 20, 50, 100]:
    ratio = (m * n) / (k * (m + n + 1))
    print(f'k={k}: {ratio:.1f}x | R:{energy(s_r)[k-1]:.1f}% G:{energy(s_g)[k-1]:.1f}% B:{energy(s_b)[k-1]:.1f}%')
