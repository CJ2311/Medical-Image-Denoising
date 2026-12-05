
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from skimage.metrics import mean_squared_error
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

# --------------------------------
# STEP 1: LOAD ORIGINAL OCT IMAGE
# --------------------------------

folder = Path("DME_OCT_images/DME/train")
image_path = sorted(folder.glob("*.jpeg"))[0]

original = Image.open(image_path).convert("L")
image = np.array(original, dtype=np.float32) / 255.0

# --------------------------------
# STEP 2: ADD ARTIFICIAL GAUSSIAN NOISE
# --------------------------------

np.random.seed(42)

noise = np.random.normal(0, 0.05, image.shape)
noisy_image = np.clip(image + noise, 0, 1)

# --------------------------------
# STEP 3: APPLY FOURIER TRANSFORM
# --------------------------------

fft_image = np.fft.fft2(noisy_image)
fft_shift = np.fft.fftshift(fft_image)

# --------------------------------
# STEP 4: CREATE GAUSSIAN LOW-PASS FILTER
# --------------------------------

rows, cols = image.shape

crow, ccol = rows // 2, cols // 2

cutoff = 40

y, x = np.ogrid[:rows, :cols]

distance = np.sqrt((x - ccol)**2 + (y - crow)**2)

filter_mask = np.exp(-(distance**2) / (2 * cutoff**2))

# --------------------------------
# STEP 5: FILTER FREQUENCY COMPONENTS
# --------------------------------

filtered_fft = fft_shift * filter_mask

# --------------------------------
# STEP 6: INVERSE FOURIER TRANSFORM
# --------------------------------

inverse_shift = np.fft.ifftshift(filtered_fft)

denoised_image = np.fft.ifft2(inverse_shift)

denoised_image = np.real(denoised_image)

denoised_image = np.clip(denoised_image, 0, 1)

# --------------------------------
# STEP 7: EVALUATE RESULTS
# --------------------------------

mse = mean_squared_error(image, denoised_image)

psnr = peak_signal_noise_ratio(
    image, denoised_image, data_range=1.0
)

ssim = structural_similarity(
    image, denoised_image, data_range=1.0
)

print("Image:", image_path.name)
print("Image dimensions:", image.shape)
print("Gaussian noise standard deviation: 0.05")
print("Filter cutoff:", cutoff)

print("\nDENOISING RESULTS")
print("MSE:", mse)
print("PSNR:", psnr, "dB")
print("SSIM:", ssim)

# --------------------------------
# STEP 8: DISPLAY RESULTS
# --------------------------------

plt.figure(figsize=(14, 9))

plt.subplot(2, 2, 1)
plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.title("Original OCT Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(noisy_image, cmap="gray", vmin=0, vmax=1)
plt.title("Image with Gaussian Noise")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(filter_mask, cmap="gray")
plt.title("Gaussian Low-Pass Filter")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(denoised_image, cmap="gray", vmin=0, vmax=1)
plt.title("Fourier Denoised Image")
plt.axis("off")

plt.tight_layout()
plt.show()
