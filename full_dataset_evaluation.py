
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict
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

NUM_IMAGES = 11348
RANDOM_SEED = 42

NOISE_SIGMA = 0.05

FOURIER_CUTOFF = 80

PDE_K = 0.05
PDE_ITERATIONS = 20
PDE_DT = 0.2

SVD_RANK = 50

METHODS = ["Fourier", "PDE", "SVD"]

csv_path = Path("full_train_results.csv")

# --------------------------------------------------
# 2. LOAD IMAGE PATHS
# --------------------------------------------------

image_paths = sorted(folder.glob("*.jpeg"))

print("\nFULL DATASET DENOISING EVALUATION")
print("=" * 65)

print("Images found:", len(image_paths))

if len(image_paths) != NUM_IMAGES:
    raise ValueError(
        f"Expected {NUM_IMAGES} images, "
        f"but found {len(image_paths)}"
    )

# --------------------------------------------------
# 3. RESUME SUPPORT
# --------------------------------------------------

completed_images = set()

valid_existing_rows = []

if csv_path.exists():

    print("\nExisting results found. Checking progress...")

    with open(csv_path, "r", newline="") as file:
        existing_rows = list(csv.DictReader(file))

    grouped = defaultdict(list)

    for row in existing_rows:
        grouped[row["Image"]].append(row)

    for image_name, image_rows in grouped.items():

        image_methods = [
            row["Method"] for row in image_rows
        ]

        if (
            len(image_rows) == 3
            and set(image_methods) == set(METHODS)
            and image_name in {p.name for p in image_paths}
        ):
            completed_images.add(image_name)
            valid_existing_rows.extend(image_rows)

    # Keep only complete image results
    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Image", "Method", "MSE", "PSNR", "SSIM"
            ]
        )

        writer.writeheader()
        writer.writerows(valid_existing_rows)

else:

    print("\nStarting a fresh evaluation...")

print("Already completed:", len(completed_images))
print("Remaining:", NUM_IMAGES - len(completed_images))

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

# --------------------------------------------------
# 7. METRIC CALCULATION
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
# 8. PROCESS ALL TRAINING IMAGES
# --------------------------------------------------

failed_images = []

completed_count = len(completed_images)

with open(csv_path, "a", newline="") as file:

    writer = csv.writer(file)

    # Add header for a new file
    if file.tell() == 0:

        writer.writerow([
            "Image",
            "Method",
            "MSE",
            "PSNR",
            "SSIM"
        ])

        file.flush()

    for index, image_path in enumerate(image_paths):

        if image_path.name in completed_images:
            continue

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

            # Apply all three methods
            fourier_result = fourier_denoising(
                noisy, FOURIER_CUTOFF
            )

            pde_result = pde_denoising(
                noisy,
                PDE_K,
                PDE_ITERATIONS,
                PDE_DT
            )

            svd_result = svd_denoising(
                noisy, SVD_RANK
            )

            # Calculate all metrics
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

            # Save all three results together
            writer.writerows(image_results)
            file.flush()

            completed_count += 1

        except Exception as error:

            failed_images.append(image_path.name)

            print(
                f"\nFAILED: {image_path.name}"
                f" | Error: {error}"
            )

        # Progress display
        processed = index + 1

        if processed % 100 == 0:

            print(
                f"Checked {processed}/{NUM_IMAGES} images"
                f" | Completed: {completed_count}"
            )

# --------------------------------------------------
# 9. READ FINAL RESULTS
# --------------------------------------------------

print("\nREADING SAVED RESULTS...")

with open(csv_path, "r", newline="") as file:

    all_results = list(csv.DictReader(file))

# --------------------------------------------------
# 10. CALCULATE FINAL AVERAGES
# --------------------------------------------------

print("\nFULL TRAINING DATASET PERFORMANCE")
print("=" * 75)

print(
    f"{'Method':<12}"
    f"{'Mean MSE':<15}"
    f"{'Mean PSNR':<15}"
    f"{'Mean SSIM':<15}"
)

print("-" * 75)

for method in METHODS:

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
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\nFINAL SUMMARY")
print("-" * 50)

print("Total training images:", NUM_IMAGES)
print("Images completed:", completed_count)
print("Images failed:", len(failed_images))
print("Total result records:", len(all_results))

print("Results saved to:", csv_path)

if failed_images:
    print("\nFailed image names:")
    for name in failed_images:
        print(name)

print("\nFULL DATASET EVALUATION FINISHED!")
