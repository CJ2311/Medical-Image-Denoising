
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
# 3. Perform SVD decomposition
# -----------------------------------

U, S, VT = np.linalg.svd(
    noisy,
    full_matrices=False
)

print("\nTotal singular values:", len(S))


# -----------------------------------
# 4. Calculate total energy
# -----------------------------------

total_energy = np.sum(S ** 2)


# -----------------------------------
# 5. Test different rank values
# -----------------------------------

k_values = [25, 50, 75, 100, 150, 200]

results = []

for k in k_values:

    U_k = U[:, :k]
    S_k = S[:k]
    VT_k = VT[:k, :]

    # Reconstruct image using selected rank
    denoised = (U_k * S_k) @ VT_k

    denoised = np.clip(denoised, 0, 1)

    # Calculate retained energy
    retained_energy = (
        np.sum(S_k ** 2) / total_energy
    ) * 100

    # Calculate evaluation metrics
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
        "k": k,
        "Energy": retained_energy,
        "MSE": mse,
        "PSNR": psnr,
        "SSIM": ssim,
        "Image": denoised
    })


# -----------------------------------
# 6. Display results table
# -----------------------------------

print("\nSVD PARAMETER TUNING RESULTS")
print("-" * 85)

print(
    f"{'Rank':<10}"
    f"{'Energy (%)':<15}"
    f"{'MSE':<15}"
    f"{'PSNR':<15}"
    f"{'SSIM':<15}"
)

for r in results:

    print(
        f"{r['k']:<10}"
        f"{r['Energy']:<15.2f}"
        f"{r['MSE']:<15.6f}"
        f"{r['PSNR']:<15.4f}"
        f"{r['SSIM']:<15.4f}"
    )


# -----------------------------------
# 7. Find best rank for each metric
# -----------------------------------

best_mse = min(results, key=lambda x: x["MSE"])
best_psnr = max(results, key=lambda x: x["PSNR"])
best_ssim = max(results, key=lambda x: x["SSIM"])

print("\nBEST SVD PARAMETERS")
print("-" * 40)

print(
    "Best MSE:",
    best_mse["k"],
    "with",
    best_mse["MSE"]
)

print(
    "Best PSNR:",
    best_psnr["k"],
    "with",
    best_psnr["PSNR"]
)

print(
    "Best SSIM:",
    best_ssim["k"],
    "with",
    best_ssim["SSIM"]
)


# -----------------------------------
# 8. Plot metric comparison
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
        [r["k"] for r in results],
        [r[metric] for r in results],
        marker="o"
    )

    ax.set_title(title)
    ax.set_xlabel("Rank (k)")
    ax.set_ylabel(metric)
    ax.grid(True)

plt.tight_layout()
plt.show()


# -----------------------------------
# 9. Display best SSIM reconstruction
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
    f"Best SSIM SVD\nRank={best_ssim['k']}"
)
plt.axis("off")

plt.tight_layout()
plt.show()
