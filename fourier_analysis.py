
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Load an OCT image
folder = Path("DME_OCT_images/DME/train")
image_path = sorted(folder.glob("*.jpeg"))[0]

img = Image.open(image_path).convert("L")
image = np.array(img, dtype=np.float32) / 255.0

# Step 1: Apply 2D Fourier Transform
fft_image = np.fft.fft2(image)

# Step 2: Shift zero frequency to the centre
fft_shift = np.fft.fftshift(fft_image)

# Step 3: Calculate magnitude spectrum
magnitude = np.abs(fft_shift)

# Step 4: Apply logarithmic scaling for display
spectrum = np.log1p(magnitude)

# Display results
plt.figure(figsize=(13, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original OCT Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(spectrum, cmap="gray")
plt.title("Fourier Magnitude Spectrum")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Original image dimensions:", image.shape)
print("FFT dimensions:", fft_image.shape)
print("Maximum magnitude:", magnitude.max())
print("Minimum magnitude:", magnitude.min())
