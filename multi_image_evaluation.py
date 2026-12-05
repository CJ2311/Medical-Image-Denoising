
import numpy as np
import random
import csv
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

folder = Path("DME_OCT_images/DME/train")

NUM_IMAGES = 50
RANDOM_SEED = 42

NOISE_SIGMA = 0.05

FOURIER_CUTOFF = 80

PDE_K = 0.05
PDE_ITERATIONS = 20
PDE_DT = 0.2

SVD_RANK = 50

# --------------------------------------------------
# 2. LOAD AND SELECT 50 IMAGES
# --------------------------------------------------

image_paths = sorted(folder.glob("*.jpeg"))

if len(image_paths) < NUM_IMAGES:
    raise ValueError(
        f"Only {len(image_paths)} images found in {folder}"
    )

random_generator = random.Random(RANDOM_SEED)

selected_paths = random_generator.sample(
    image_paths, NUM_IMAGES
)

print("MULTI-IMAGE DENOISING EVALUATION")
print("-" * 55)
print("Total images available:", len(image_paths))
print("Images selected:", len(selected_paths))


# --------------------------------------------------
# 3. FOURIER DENOISING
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


# --------------------------------------------------
# 4. PDE-BASED ANISOTROPIC DIFFUSION
# --------------------------------------------------

def pde_denoising(image, K=0.05, iterations=20, dt=0.2):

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


# --------------------------------------------------
# 5. SVD DENOISING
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


# --------------------------------------------------
# 6. CALCULATE IMAGE METRICS
# --------------------------------------------------

def calculate_metrics(original, denoised):

    mse = mean_squared_error(original, denoised)

    psnr = peak_signal_noise_ratio(
        original, denoised, data_range=1.0
    )

    ssim = structural_similarity(
        original, denoised, data_range=1.0
    )

    return mse, psnr, ssim


# --------------------------------------------------
# 7. PROCESS ALL 50 IMAGES
# --------------------------------------------------

results = []

for i, image_path in enumerate(selected_paths):

    print(
        f"\nProcessing image {i + 1}/{NUM_IMAGES}: "
        f"{image_path.name}"
    )

    # Load original image
    img = Image.open(image_path).convert("L")

    original = np.array(
        img, dtype=np.float32
    ) / 255.0

    # Generate reproducible Gaussian noise
    rng = np.random.default_rng(RANDOM_SEED + i)

    noise = rng.normal(
        0, NOISE_SIGMA, original.shape
    )

    noisy = np.clip(original + noise, 0, 1)

    # Apply all three methods to the SAME noisy image
    fourier_result = fourier_denoising(
        noisy, FOURIER_CUTOFF
    )

    pde_result = pde_denoising(
        noisy, PDE_K, PDE_ITERATIONS, PDE_DT
    )

    svd_result = svd_denoising(
        noisy, SVD_RANK
    )

    # Calculate metrics
    for method, denoised in [
        ("Fourier", fourier_result),
        ("PDE", pde_result),
        ("SVD", svd_result)
    ]:

        mse, psnr, ssim = calculate_metrics(
            original, denoised
        )

        results.append([
            image_path.name,
            method,
            mse,
            psnr,
            ssim
        ])


# --------------------------------------------------
# 8. SAVE INDIVIDUAL RESULTS TO CSV
# --------------------------------------------------

csv_path = Path("multi_image_results.csv")

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Method",
        "MSE",
        "PSNR",
        "SSIM"
    ])

    writer.writerows(results)

print("\nIndividual results saved to:", csv_path)


# --------------------------------------------------
# 9. CALCULATE AVERAGE AND STANDARD DEVIATION
# --------------------------------------------------

print("\nAVERAGE PERFORMANCE ACROSS 50 IMAGES")
print("-" * 75)

print(
    f"{'Method':<12}"
    f"{'Mean MSE':<15}"
    f"{'Mean PSNR':<15}"
    f"{'Mean SSIM':<15}"
)

print("-" * 75)

for method in ["Fourier", "PDE", "SVD"]:

    method_results = [
        row for row in results if row[1] == method
    ]

    mse_values = np.array(
        [row[2] for row in method_results]
    )

    psnr_values = np.array(
        [row[3] for row in method_results]
    )

    ssim_values = np.array(
        [row[4] for row in method_results]
    )

    print(
        f"{method:<12}"
        f"{np.mean(mse_values):<15.6f}"
        f"{np.mean(psnr_values):<15.4f}"
        f"{np.mean(ssim_values):<15.4f}"
    )

    print(
        f"{'Std dev':<12}"
        f"{np.std(mse_values, ddof=1):<15.6f}"
        f"{np.std(psnr_values, ddof=1):<15.4f}"
        f"{np.std(ssim_values, ddof=1):<15.4f}"
    )

    print("-" * 75)

print("\nMULTI-IMAGE EVALUATION COMPLETED!")
