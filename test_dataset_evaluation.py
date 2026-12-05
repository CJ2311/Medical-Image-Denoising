
import numpy as np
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

folder = Path("DME_OCT_images/DME/test")

NUM_IMAGES = 242
RANDOM_SEED = 42

NOISE_SIGMA = 0.05

# Fourier parameters
FOURIER_CUTOFF = 80

# PDE parameters
PDE_K = 0.05
PDE_ITERATIONS = 20
PDE_DT = 0.2

# SVD parameters
SVD_RANK = 50

csv_path = Path("test_results.csv")

# --------------------------------------------------
# 2. LOAD IMAGE PATHS
# --------------------------------------------------

image_paths = sorted(folder.glob("*.jpeg"))

print("\nINDEPENDENT TEST DATASET EVALUATION")
print("=" * 65)

print("Images found:", len(image_paths))

if len(image_paths) != NUM_IMAGES:
    raise ValueError(
        f"Expected {NUM_IMAGES} images, "
        f"but found {len(image_paths)}"
    )

# Prevent accidentally overwriting previous results
if csv_path.exists():
    raise FileExistsError(
        "test_results.csv already exists. "
        "Rename or back it up before starting a new run."
    )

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
# 6. METRIC CALCULATION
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

# --------------------------------------------------
# 7. PROCESS ALL TEST IMAGES
# --------------------------------------------------

failed_images = []

header = [
    "Image",
    "Method",
    "MSE",
    "PSNR",
    "SSIM"
]

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(header)

    for index, image_path in enumerate(image_paths):

        try:

            # Load original image
            img = Image.open(image_path).convert("L")

            original = np.array(
                img, dtype=np.float32
            ) / 255.0

            # Generate reproducible Gaussian noise
            rng = np.random.default_rng(
                RANDOM_SEED + index
            )

            noise = rng.normal(
                0, NOISE_SIGMA, original.shape
            )

            noisy = np.clip(
                original + noise, 0, 1
            )

            # Apply Fourier denoising
            fourier_result = fourier_denoising(
                noisy, FOURIER_CUTOFF
            )

            # Apply PDE denoising
            pde_result = pde_denoising(
                noisy,
                PDE_K,
                PDE_ITERATIONS,
                PDE_DT
            )

            # Apply SVD denoising
            svd_result = svd_denoising(
                noisy, SVD_RANK
            )

            # Calculate metrics
            image_results = []

            for method, denoised in [
                ("Fourier", fourier_result),
                ("PDE", pde_result),
                ("SVD", svd_result)
            ]:

                mse, psnr, ssim = calculate_metrics(
                    original, denoised
                )

                image_results.append([
                    image_path.name,
                    method,
                    mse,
                    psnr,
                    ssim
                ])

            # Save results
            writer.writerows(image_results)

            file.flush()

        except Exception as error:

            failed_images.append(image_path.name)

            print(
                f"\nFAILED: {image_path.name}"
                f" | Error: {error}"
            )

        # Display progress
        processed = index + 1

        if processed % 10 == 0 or processed == NUM_IMAGES:

            print(
                f"Processed {processed}/{NUM_IMAGES} images"
            )

# --------------------------------------------------
# 8. READ RESULTS
# --------------------------------------------------

print("\nCALCULATING FINAL TEST RESULTS...")

with open(csv_path, "r", newline="") as file:

    all_results = list(csv.DictReader(file))

# --------------------------------------------------
# 9. CALCULATE AVERAGE PERFORMANCE
# --------------------------------------------------

methods = ["Fourier", "PDE", "SVD"]

print("\nINDEPENDENT TEST DATASET PERFORMANCE")
print("=" * 75)

print(
    f"{'Method':<12}"
    f"{'Mean MSE':<15}"
    f"{'Mean PSNR':<15}"
    f"{'Mean SSIM':<15}"
)

print("-" * 75)

for method in methods:

    method_rows = [
        row for row in all_results
        if row["Method"] == method
    ]

    mse = np.array([
        float(row["MSE"]) for row in method_rows
    ])

    psnr = np.array([
        float(row["PSNR"]) for row in method_rows
    ])

    ssim = np.array([
        float(row["SSIM"]) for row in method_rows
    ])

    if len(mse) == 0:
        continue

    print(
        f"{method:<12}"
        f"{np.mean(mse):<15.6f}"
        f"{np.mean(psnr):<15.4f}"
        f"{np.mean(ssim):<15.4f}"
    )

    print(
        f"{'Std dev':<12}"
        f"{np.std(mse, ddof=1):<15.6f}"
        f"{np.std(psnr, ddof=1):<15.4f}"
        f"{np.std(ssim, ddof=1):<15.4f}"
    )

    print("-" * 75)

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\nFINAL SUMMARY")
print("-" * 50)

print("Total test images:", NUM_IMAGES)

print(
    "Successfully processed images:",
    len(set(row["Image"] for row in all_results))
)

print("Failed images:", len(failed_images))

print("Total result records:", len(all_results))

print("Results saved to:", csv_path)

if failed_images:

    print("\nFailed image names:")

    for name in failed_images:
        print(name)

print("\nINDEPENDENT TEST EVALUATION FINISHED!")
