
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
# 5. Apply Fourier denoising
# -----------------------------------

fourier_result = fourier_denoising(
    noisy,
    cutoff=80
)


# -----------------------------------
# 6. Apply PDE to Fourier output
# -----------------------------------

hybrid_result = anisotropic_diffusion(
    fourier_result,
    K=0.05,
    iterations=20,
    dt=0.2
)


# -----------------------------------
# 7. Calculate evaluation metrics
# -----------------------------------

def calculate_metrics(reference, denoised):

    mse = mean_squared_error(reference, denoised)

    psnr = peak_signal_noise_ratio(
        reference,
        denoised,
        data_range=1.0
    )

    ssim = structural_similarity(
        reference,
        denoised,
        data_range=1.0
    )

    return mse, psnr, ssim


fourier_metrics = calculate_metrics(
    original,
    fourier_result
)

pde_metrics = calculate_metrics(
    original,
    anisotropic_diffusion(
        noisy,
        K=0.05,
        iterations=20,
        dt=0.2
    )
)

hybrid_metrics = calculate_metrics(
    original,
    hybrid_result
)


# -----------------------------------
# 8. Display comparison table
# -----------------------------------

print("\nFOURIER + PDE HYBRID RESULTS")
print("-" * 75)

print(
    f"{'Method':<15}"
    f"{'MSE':<15}"
    f"{'PSNR':<15}"
    f"{'SSIM':<15}"
)

methods = [
    ("Fourier", fourier_metrics),
    ("PDE", pde_metrics),
    ("Hybrid", hybrid_metrics)
]

for name, metrics in methods:

    print(
        f"{name:<15}"
        f"{metrics[0]:<15.6f}"
        f"{metrics[1]:<15.4f}"
        f"{metrics[2]:<15.4f}"
    )


# -----------------------------------
# 9. Display image comparison
# -----------------------------------

plt.figure(figsize=(15, 8))

images = [
    original,
    noisy,
    fourier_result,
    anisotropic_diffusion(
        noisy,
        K=0.05,
        iterations=20,
        dt=0.2
    ),
    hybrid_result
]

titles = [
    "Original Image",
    "Noisy Image",
    "Fourier Denoising",
    "PDE Denoising",
    "Fourier + PDE Hybrid"
]

for i in range(5):

    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()


# -----------------------------------
# 10. Display hybrid difference image
# -----------------------------------

difference = np.abs(original - hybrid_result)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(hybrid_result, cmap="gray")
plt.title("Hybrid Denoised Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(difference, cmap="hot")
plt.title("Difference from Original")
plt.axis("off")

plt.tight_layout()
plt.show()
