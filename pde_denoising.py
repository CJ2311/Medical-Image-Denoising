
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

from skimage.metrics import mean_squared_error
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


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

noise = np.random.normal(
    0, 0.05, image.shape
)

noisy_image = np.clip(
    image + noise, 0, 1
)


# -----------------------------------
# STEP 3: PERONA-MALIK DIFFUSION
# -----------------------------------

def anisotropic_diffusion(img, iterations=30,
                          K=0.1, dt=0.2):

    result = img.copy()

    for _ in range(iterations):

        # Calculate differences with neighbours
        north = np.zeros_like(result)
        south = np.zeros_like(result)
        east = np.zeros_like(result)
        west = np.zeros_like(result)

        north[1:, :] = result[:-1, :] - result[1:, :]
        south[:-1, :] = result[1:, :] - result[:-1, :]

        east[:, :-1] = result[:, 1:] - result[:, :-1]
        west[:, 1:] = result[:, :-1] - result[:, 1:]

        # Calculate diffusion coefficients
        c_n = 1 / (1 + (north / K)**2)
        c_s = 1 / (1 + (south / K)**2)
        c_e = 1 / (1 + (east / K)**2)
        c_w = 1 / (1 + (west / K)**2)

        # Update image using finite differences
        result += dt * (
            c_n * north +
            c_s * south +
            c_e * east +
            c_w * west
        )

    return np.clip(result, 0, 1)


denoised_image = anisotropic_diffusion(
    noisy_image,
    iterations=30,
    K=0.1,
    dt=0.2
)


# -----------------------------------
# STEP 4: EVALUATE RESULTS
# -----------------------------------

mse = mean_squared_error(
    image, denoised_image
)

psnr = peak_signal_noise_ratio(
    image, denoised_image, data_range=1.0
)

ssim = structural_similarity(
    image, denoised_image, data_range=1.0
)

print("Image:", image_path.name)

print("\nPDE DENOISING RESULTS")
print("Iterations: 30")
print("K:", 0.1)
print("Time step:", 0.2)

print("\nMSE:", mse)
print("PSNR:", psnr, "dB")
print("SSIM:", ssim)


# -----------------------------------
# STEP 5: DISPLAY RESULTS
# -----------------------------------

plt.figure(figsize=(14, 9))

plt.subplot(2, 2, 1)
plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.title("Original OCT Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(noisy_image, cmap="gray", vmin=0, vmax=1)
plt.title("Gaussian Noisy OCT")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(image - noisy_image, cmap="gray")
plt.title("Difference: Original - Noisy")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(denoised_image, cmap="gray", vmin=0, vmax=1)
plt.title("PDE Denoised OCT")
plt.axis("off")

plt.tight_layout()
plt.show()
