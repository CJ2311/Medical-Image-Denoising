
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
# STEP 1: LOAD ORIGINAL OCT IMAGE
# -----------------------------------

folder = Path("DME_OCT_images/DME/train")

image_path = sorted(folder.glob("*.jpeg"))[0]

original = Image.open(image_path).convert("L")

image = np.array(original, dtype=np.float32) / 255.0

# -----------------------------------
# STEP 2: ADD GAUSSIAN NOISE
# -----------------------------------

np.random.seed(42)

noise = np.random.normal(0, 0.05, image.shape)

noisy_image = np.clip(image + noise, 0, 1)

# -----------------------------------
# STEP 3: APPLY FOURIER FILTER
# -----------------------------------

def fourier_filter(img, cutoff):

    fft_image = np.fft.fft2(img)

    fft_shift = np.fft.fftshift(fft_image)

    rows, cols = img.shape

    crow, ccol = rows // 2, cols // 2

    y, x = np.ogrid[:rows, :cols]

    distance = np.sqrt(
        (x - ccol)**2 + (y - crow)**2
    )

    filter_mask = np.exp(
        -(distance**2) / (2 * cutoff**2)
    )

    filtered_fft = fft_shift * filter_mask

    inverse_shift = np.fft.ifftshift(filtered_fft)

    result = np.real(np.fft.ifft2(inverse_shift))

    return np.clip(result, 0, 1)


# -----------------------------------
# STEP 4: TEST DIFFERENT CUTOFFS
# -----------------------------------

cutoff_values = [20, 30, 40, 50, 60, 80]

results = []

denoised_images = []

for cutoff in cutoff_values:

    denoised = fourier_filter(noisy_image, cutoff)

    mse = mean_squared_error(image, denoised)

    psnr = peak_signal_noise_ratio(
        image, denoised, data_range=1.0
    )

    ssim = structural_similarity(
        image, denoised, data_range=1.0
    )

    results.append([cutoff, mse, psnr, ssim])

    denoised_images.append(denoised)


# -----------------------------------
# STEP 5: PRINT RESULTS
# -----------------------------------

print("FOURIER PARAMETER TUNING")
print("Image:", image_path.name)

print("\nCutoff | MSE | PSNR | SSIM")

for row in results:

    print(
        f"{row[0]:6} | "
        f"{row[1]:.6f} | "
        f"{row[2]:.4f} | "
        f"{row[3]:.4f}"
    )

# Find best settings according to each metric

best_mse = min(results, key=lambda r: r[1])
best_psnr = max(results, key=lambda r: r[2])
best_ssim = max(results, key=lambda r: r[3])

print("\nBEST RESULTS")

print("Lowest MSE cutoff:", best_mse[0])
print("Highest PSNR cutoff:", best_psnr[0])
print("Highest SSIM cutoff:", best_ssim[0])


# -----------------------------------
# STEP 6: PLOT METRIC COMPARISONS
# -----------------------------------

cutoffs = [r[0] for r in results]
mse_values = [r[1] for r in results]
psnr_values = [r[2] for r in results]
ssim_values = [r[3] for r in results]

plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.plot(cutoffs, mse_values, marker="o")
plt.title("MSE vs Cutoff")
plt.xlabel("Cutoff")
plt.ylabel("MSE")
plt.grid()

plt.subplot(1, 3, 2)
plt.plot(cutoffs, psnr_values, marker="o")
plt.title("PSNR vs Cutoff")
plt.xlabel("Cutoff")
plt.ylabel("PSNR (dB)")
plt.grid()

plt.subplot(1, 3, 3)
plt.plot(cutoffs, ssim_values, marker="o")
plt.title("SSIM vs Cutoff")
plt.xlabel("Cutoff")
plt.ylabel("SSIM")
plt.grid()

plt.tight_layout()
plt.show()


# -----------------------------------
# STEP 7: DISPLAY FILTERED IMAGES
# -----------------------------------

plt.figure(figsize=(15, 9))

for i, cutoff in enumerate(cutoff_values):

    plt.subplot(2, 3, i + 1)

    plt.imshow(
        denoised_images[i],
        cmap="gray",
        vmin=0,
        vmax=1
    )

    plt.title(f"Cutoff = {cutoff}")

    plt.axis("off")

plt.tight_layout()
plt.show()
