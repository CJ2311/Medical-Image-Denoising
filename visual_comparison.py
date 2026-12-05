
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

folder = Path("DME_OCT_images/DME/test")

RANDOM_SEED = 42
NOISE_SIGMA = 0.05

# Select test image
IMAGE_INDEX = 0

# Fourier parameters
FOURIER_CUTOFF = 80

# PDE parameters
PDE_K = 0.05
PDE_ITERATIONS = 20
PDE_DT = 0.2

# SVD parameters
SVD_RANK = 50

output_path = Path("visual_comparison_test.png")

# --------------------------------------------------
# 2. LOAD IMAGE
# --------------------------------------------------

image_paths = sorted(folder.glob("*.jpeg"))

if len(image_paths) == 0:
    raise FileNotFoundError("No test images found!")

if IMAGE_INDEX >= len(image_paths):
    raise ValueError("Selected image index is out of range.")

image_path = image_paths[IMAGE_INDEX]

print("\nVISUAL COMPARISON OF DENOISING METHODS")
print("=" * 55)

print("Selected image:", image_path.name)

img = Image.open(image_path).convert("L")

original = np.array(
    img, dtype=np.float32
) / 255.0

print("Image dimensions:", original.shape)

# --------------------------------------------------
# 3. GENERATE GAUSSIAN NOISE
# --------------------------------------------------

rng = np.random.default_rng(
    RANDOM_SEED + IMAGE_INDEX
)

noise = rng.normal(
    0, NOISE_SIGMA, original.shape
)

noisy = np.clip(
    original + noise, 0, 1
)

print("Gaussian noise added.")
print("Noise standard deviation:", NOISE_SIGMA)

# --------------------------------------------------
# 4. FOURIER DENOISING
# --------------------------------------------------

def fourier_denoising(image, cutoff=80):

    rows, cols = image.shape

    y, x = np.ogrid[:rows, :cols]

    center_y = rows // 2
    center_x = cols // 2

    distance = np.sqrt(
        (y - center_y)**2 + (x - center_x)**2
    )

    gaussian_filter = np.exp(
        -(distance**2) / (2 * cutoff**2)
    )

    fft_image = np.fft.fft2(image)

    fft_shift = np.fft.fftshift(fft_image)

    filtered = fft_shift * gaussian_filter

    result = np.real(
        np.fft.ifft2(np.fft.ifftshift(filtered))
    )

    return np.clip(result, 0, 1)


fourier_result = fourier_denoising(
    noisy, FOURIER_CUTOFF
)

# --------------------------------------------------
# 5. PDE-BASED ANISOTROPIC DIFFUSION
# --------------------------------------------------

def pde_denoising(
    image, K=0.05, iterations=20, dt=0.2
):

    u = image.copy()

    for _ in range(iterations):

        north = np.roll(u, 1, axis=0) - u
        south = np.roll(u, -1, axis=0) - u
        east = np.roll(u, -1, axis=1) - u
        west = np.roll(u, 1, axis=1) - u

        c_north = 1 / (1 + (north / K)**2)
        c_south = 1 / (1 + (south / K)**2)
        c_east = 1 / (1 + (east / K)**2)
        c_west = 1 / (1 + (west / K)**2)

        u = u + dt * (
            c_north * north
            + c_south * south
            + c_east * east
            + c_west * west
        )

    return np.clip(u, 0, 1)


pde_result = pde_denoising(
    noisy,
    PDE_K,
    PDE_ITERATIONS,
    PDE_DT
)

# --------------------------------------------------
# 6. SVD DENOISING
# --------------------------------------------------

def svd_denoising(image, rank=50):

    U, S, VT = np.linalg.svd(
        image, full_matrices=False
    )

    k = min(rank, len(S))

    result = (
        U[:, :k] * S[:k]
    ) @ VT[:k, :]

    return np.clip(result, 0, 1)


svd_result = svd_denoising(
    noisy, SVD_RANK
)

# --------------------------------------------------
# 7. CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(original, denoised):

    mse = mean_squared_error(
        original, denoised
    )

    psnr = peak_signal_noise_ratio(
        original, denoised, data_range=1.0
    )

    ssim = structural_similarity(
        original, denoised, data_range=1.0
    )

    return mse, psnr, ssim


results = [
    ("Noisy", noisy),
    ("Fourier", fourier_result),
    ("PDE", pde_result),
    ("SVD", svd_result)
]

print("\nIMAGE QUALITY METRICS")
print("-" * 65)

print(
    f"{'Method':<12}"
    f"{'MSE':<15}"
    f"{'PSNR':<15}"
    f"{'SSIM':<15}"
)

for method, result in results:

    mse, psnr, ssim = calculate_metrics(
        original, result
    )

    print(
        f"{method:<12}"
        f"{mse:<15.6f}"
        f"{psnr:<15.4f}"
        f"{ssim:<15.4f}"
    )

# --------------------------------------------------
# 8. DISPLAY VISUAL COMPARISON
# --------------------------------------------------

images = [
    original,
    noisy,
    fourier_result,
    pde_result,
    svd_result
]

titles = [
    "Original",
    "Noisy Image",
    "Fourier Denoising",
    "PDE Denoising",
    "SVD Denoising"
]

fig, axes = plt.subplots(
    1, 5, figsize=(20, 5)
)

for ax, image, title in zip(
    axes, images, titles
):

    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold"
    )

    ax.axis("off")

fig.suptitle(
    f"OCT Image Denoising Comparison - {image_path.name}",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

# --------------------------------------------------
# 9. SAVE COMPARISON IMAGE
# --------------------------------------------------

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nComparison image saved successfully!")
print("Output file:", output_path)

plt.show()

print("\nVISUAL COMPARISON FINISHED!")
