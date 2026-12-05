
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
# STEP 3: APPLY SVD
# -----------------------------------

U, singular_values, VT = np.linalg.svd(
    noisy_image,
    full_matrices=False
)


# -----------------------------------
# STEP 4: SELECT TOP K SINGULAR VALUES
# -----------------------------------

k = 100

U_k = U[:, :k]

S_k = singular_values[:k]

VT_k = VT[:k, :]


# -----------------------------------
# STEP 5: RECONSTRUCT IMAGE
# -----------------------------------

denoised_image = (
    U_k * S_k
) @ VT_k

denoised_image = np.clip(
    denoised_image, 0, 1
)


# -----------------------------------
# STEP 6: CALCULATE RETAINED ENERGY
# -----------------------------------

total_energy = np.sum(singular_values ** 2)

retained_energy = np.sum(S_k ** 2)

energy_percentage = (
    retained_energy / total_energy
) * 100


# -----------------------------------
# STEP 7: EVALUATE RESULTS
# -----------------------------------

mse = mean_squared_error(
    image, denoised_image
)

psnr = peak_signal_noise_ratio(
    image,
    denoised_image,
    data_range=1.0
)

ssim = structural_similarity(
    image,
    denoised_image,
    data_range=1.0
)


print("Image:", image_path.name)

print("\nSVD DENOISING RESULTS")

print("Image dimensions:", image.shape)
print("Selected rank (k):", k)

print("Total singular values:", len(singular_values))

print(
    "Retained energy:",
    round(energy_percentage, 2), "%"
)

print("\nMSE:", mse)
print("PSNR:", psnr, "dB")
print("SSIM:", ssim)


# -----------------------------------
# STEP 8: DISPLAY RESULTS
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
plt.imshow(
    denoised_image,
    cmap="gray",
    vmin=0,
    vmax=1
)
plt.title("SVD Denoised OCT (k=100)")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.plot(singular_values)
plt.title("Singular Value Distribution")
plt.xlabel("Singular Value Index")
plt.ylabel("Magnitude")
plt.grid()

plt.tight_layout()
plt.show()
