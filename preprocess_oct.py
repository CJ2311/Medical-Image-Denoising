
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Select one actual DME OCT image
folder = Path("DME_OCT_images/DME/train")
image_path = sorted(folder.glob("*.jpeg"))[0]

# Load original image
original = Image.open(image_path)

# Convert to grayscale
gray = original.convert("L")

# Convert into a NumPy array
image = np.array(gray, dtype=np.float32)

# Normalize pixel values between 0 and 1
normalized = image / 255.0

# Display image information
print("Image:", image_path.name)
print("Dimensions:", image.shape)
print("Original pixel range:", image.min(), "-", image.max())
print("Normalized pixel range:", normalized.min(), "-", normalized.max())
print("Mean intensity:", normalized.mean())
print("Standard deviation:", normalized.std())

# Display original, grayscale and normalized images
plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original OCT")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image, cmap="gray")
plt.title("Grayscale OCT")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(normalized, cmap="gray", vmin=0, vmax=1)
plt.title("Normalized OCT")
plt.axis("off")

plt.tight_layout()
plt.show()

# Plot intensity histogram
plt.figure(figsize=(8, 4))
plt.hist(normalized.ravel(), bins=50)
plt.title("OCT Image Intensity Histogram")
plt.xlabel("Normalized Pixel Intensity")
plt.ylabel("Frequency")
plt.show()