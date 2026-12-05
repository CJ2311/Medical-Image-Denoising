
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

# -----------------------------------
# 1. Load original OCT image
# -----------------------------------

folder = Path("DME_OCT_images/DME/train")
image_path = sorted(folder.glob("*.jpeg"))[0]

img = Image.open(image_path).convert("L")
original = np.array(img, dtype=np.float32) / 255.0

print("Image:", image_path.name)
print("Image dimensions:", original.shape)


# -----------------------------------
# 2. Generate Gaussian noise
# -----------------------------------

np.random.seed(42)

noise = np.random.normal(0, 0.05, original.shape)
noisy = np.clip(original + noise, 0, 1)


# -----------------------------------
# 3. Fourier Gaussian low-pass filter
# -----------------------------------

def fourier_denoising(image, cutoff):

    rows, cols = image.shape

    fft_image = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft_image)

    center_row = rows // 2
    center_col = cols // 2

    y, x = np.ogrid[:rows, :cols]

    distance = np.sqrt(
        (y - center_row) ** 2 +
        (x - center_col) ** 2
    )

    gaussian_filter = np.exp(
        -(distance ** 2) / (2 * cutoff ** 2)
    )

    filtered_fft = fft_shift * gaussian_filter

    inverse_shift = np.fft.ifftshift(filtered_fft)

    result = np.fft.ifft2(inverse_shift)

    return np.clip(np.real(result), 0, 1)


# -----------------------------------
# 4. PDE anisotropic diffusion
# -----------------------------------

def anisotropic_diffusion(image, K, iterations, dt):

    result = image.copy()

    for i in range(iterations):

        north = np.zeros_like(result)
        south = np.zeros_like(result)
        east = np.zeros_like(result)
        west = np.zeros_like(result)

        north[1:, :] = result[:-1, :] - result[1:, :]
        south[:-1, :] = result[1:, :] - result[:-1, :]
        east[:, :-1] = result[:, 1:] - result[:, :-1]
        west[:, 1:] = result[:, :-1] - result[:, 1:]

        cN = 1 / (1 + (north / K) ** 2)
        cS = 1 / (1 + (south / K) ** 2)
        cE = 1 / (1 + (east / K) ** 2)
        cW = 1 / (1 + (west / K) ** 2)

        result += dt * (
            cN * north +
            cS * south +
            cE * east +
            cW * west
        )

    return np.clip(result, 0, 1)


# -----------------------------------
# 5. Apply Fourier filtering first
# -----------------------------------

fourier_result = fourier_denoising(
    noisy,
    cutoff=80
)


# -----------------------------------
# 6. Hybrid parameter experiments
# -----------------------------------

iteration_values = [0, 2, 5, 10, 15, 20]

K = 0.05
dt = 0.2

results = []

for iterations in iteration_values:

    if iterations == 0:
        denoised = fourier_result.copy()

    else:
        denoised = anisotropic_diffusion(
            fourier_result,
            K=K,
            iterations=iterations,
            dt=dt
        )

    mse = mean_squared_error(original, denoised)

    psnr = peak_signal_noise_ratio(
        original,
        denoised,
        data_range=1.0
    )

    ssim = structural_similarity(
        original,
        denoised,
        data_range=1.0
    )

    results.append({
        "Iterations": iterations,
        "MSE": mse,
        "PSNR": psnr,
        "SSIM": ssim,
        "Image": denoised
    })


# -----------------------------------
# 7. Display results table
# -----------------------------------

print("\nHYBRID PARAMETER TUNING RESULTS")
print("-" * 75)

print(
    f"{'Iterations':<15}"
    f"{'MSE':<15}"
    f"{'PSNR':<15}"
    f"{'SSIM':<15}"
)

for r in results:

    print(
        f"{r['Iterations']:<15}"
        f"{r['MSE']:<15.6f}"
        f"{r['PSNR']:<15.4f}"
        f"{r['SSIM']:<15.4f}"
    )


# -----------------------------------
# 8. Find best parameters for each metric
# -----------------------------------

best_mse = min(results, key=lambda x: x["MSE"])
best_psnr = max(results, key=lambda x: x["PSNR"])
best_ssim = max(results, key=lambda x: x["SSIM"])

print("\nBEST HYBRID PARAMETERS")
print("-" * 40)

print(
    "Best MSE:",
    best_mse["Iterations"],
    "iterations,",
    best_mse["MSE"]
)

print(
    "Best PSNR:",
    best_psnr["Iterations"],
    "iterations,",
    best_psnr["PSNR"]
)

print(
    "Best SSIM:",
    best_ssim["Iterations"],
    "iterations,",
    best_ssim["SSIM"]
)


# -----------------------------------
# 9. Plot metric comparison
# -----------------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

metrics = ["MSE", "PSNR", "SSIM"]

titles = [
    "MSE (Lower is Better)",
    "PSNR (Higher is Better)",
    "SSIM (Higher is Better)"
]

for ax, metric, title in zip(axes, metrics, titles):

    ax.plot(
        [r["Iterations"] for r in results],
        [r[metric] for r in results],
        marker="o"
    )

    ax.set_title(title)
    ax.set_xlabel("PDE Iterations")
    ax.set_ylabel(metric)
    ax.grid(True)

plt.tight_layout()
plt.show()


# -----------------------------------
# 10. Display best SSIM result
# -----------------------------------

plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
plt.imshow(original, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(noisy, cmap="gray")
plt.title("Noisy Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(best_ssim["Image"], cmap="gray")
plt.title(
    f"Best SSIM Hybrid\n"
    f"Iterations={best_ssim['Iterations']}"
)
plt.axis("off")

plt.tight_layout()
plt.show()
