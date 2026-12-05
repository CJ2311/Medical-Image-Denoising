
import csv
import numpy as np
from collections import Counter

csv_path = "multi_image_results.csv"

with open(csv_path, "r", newline="") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

print("MULTI-IMAGE RESULT VERIFICATION")
print("-" * 50)

# Check total records
print("Total records:", len(rows))

# Check unique images
images = set(row["Image"] for row in rows)
print("Unique images:", len(images))

# Check methods
methods = ["Fourier", "PDE", "SVD"]

for method in methods:
    count = sum(row["Method"] == method for row in rows)
    print(f"{method} records:", count)

# Check duplicate image-method combinations
combinations = [
    (row["Image"], row["Method"]) for row in rows
]

duplicates = [
    item for item, count in Counter(combinations).items()
    if count > 1
]

print("Duplicate combinations:", len(duplicates))

# Check missing methods for each image
incomplete = []

for image in images:
    image_methods = {
        row["Method"] for row in rows
        if row["Image"] == image
    }

    if image_methods != set(methods):
        incomplete.append(image)

print("Images with missing methods:", len(incomplete))

# Recalculate averages
print("\nRECALCULATED METRICS")
print("-" * 65)

for method in methods:

    method_rows = [
        row for row in rows if row["Method"] == method
    ]

    mse = np.array([float(row["MSE"]) for row in method_rows])
    psnr = np.array([float(row["PSNR"]) for row in method_rows])
    ssim = np.array([float(row["SSIM"]) for row in method_rows])

    print(f"\n{method}")
    print("Mean MSE:", np.mean(mse))
    print("Mean PSNR:", np.mean(psnr))
    print("Mean SSIM:", np.mean(ssim))

print("\nVERIFICATION COMPLETED")
