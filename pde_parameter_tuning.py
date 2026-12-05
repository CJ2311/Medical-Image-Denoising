
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

# -----------------------------------
# 1. Load original image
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
# 3. Perona-Malik diffusion function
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
# 4. Parameter combinations
# -----------------------------------

K_values = [0.05, 0.10, 0.15, 0.20]
iteration_values = [20, 30]

dt = 0.2

results = []


# -----------------------------------
# 5. Run all experiments
# -----------------------------------

for K in K_values:

    for iterations in iteration_values:

        denoised = anisotropic_diffusion(
            noisy,
            K,
            iterations,
            dt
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
            "K": K,
            "Iterations": iterations,
            "MSE": mse,
            "PSNR": psnr,
            "SSIM": ssim,
            "Image": denoised
        })


# -----------------------------------
# 6. Display results
# -----------------------------------

print("\nPDE PARAMETER TUNING RESULTS")
print("-" * 75)

print(f"{'K':<10}{'Iterations':<15}{'MSE':<15}{'PSNR':<15}{'SSIM':<15}")

for r in results:

    print(
        f"{r['K']:<10.2f}"
        f"{r['Iterations']:<15}"
        f"{r['MSE']:<15.6f}"
        f"{r['PSNR']:<15.4f}"
        f"{r['SSIM']:<15.4f}"
    )


# -----------------------------------
# 7. Find best parameter for each metric
# -----------------------------------

best_mse = min(results, key=lambda x: x["MSE"])
best_psnr = max(results, key=lambda x: x["PSNR"])
best_ssim = max(results, key=lambda x: x["SSIM"])

print("\nBEST PARAMETERS")
print("-" * 40)

print("Best MSE:")
print(best_mse["K"], best_mse["Iterations"], best_mse["MSE"])

print("\nBest PSNR:")
print(best_psnr["K"], best_psnr["Iterations"], best_psnr["PSNR"])

print("\nBest SSIM:")
print(best_ssim["K"], best_ssim["Iterations"], best_ssim["SSIM"])


# -----------------------------------
# 8. Display best SSIM result
# -----------------------------------

plt.figure(figsize=(12, 4))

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
    f"Best SSIM PDE\nK={best_ssim['K']}, "
    f"Iterations={best_ssim['Iterations']}"
)
plt.axis("off")

plt.tight_layout()
plt.show()


# -----------------------------------
# 9. Plot parameter tuning results
# -----------------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

metrics = ["MSE", "PSNR", "SSIM"]
titles = ["MSE (Lower is Better)",
          "PSNR (Higher is Better)",
          "SSIM (Higher is Better)"]

for ax, metric, title in zip(axes, metrics, titles):

    for K in K_values:

        selected = [
            r for r in results if r["K"] == K
        ]

        ax.plot(
            [r["Iterations"] for r in selected],
            [r[metric] for r in selected],
            marker="o",
            label=f"K={K}"
        )

    ax.set_title(title)
    ax.set_xlabel("Iterations")
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.show()
