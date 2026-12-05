
import csv
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# 1. LOAD CSV FILE
# --------------------------------------------------

csv_path = Path("full_train_results.csv")

if not csv_path.exists():
    raise FileNotFoundError(
        "full_train_results.csv was not found!"
    )

with open(csv_path, "r", newline="") as file:
    rows = list(csv.DictReader(file))

print("\nFULL TRAINING RESULTS VERIFICATION")
print("=" * 55)

# --------------------------------------------------
# 2. CHECK TOTAL RECORDS
# --------------------------------------------------

print("\nTotal records:", len(rows))

# --------------------------------------------------
# 3. CHECK UNIQUE IMAGES
# --------------------------------------------------

images = set(row["Image"] for row in rows)

print("Unique images:", len(images))

# --------------------------------------------------
# 4. CHECK METHOD COUNTS
# --------------------------------------------------

method_counts = defaultdict(int)

for row in rows:
    method_counts[row["Method"]] += 1

print("\nMETHOD COUNTS")

for method in ["Fourier", "PDE", "SVD"]:
    print(
        f"{method}: {method_counts[method]}"
    )

# --------------------------------------------------
# 5. CHECK DUPLICATES
# --------------------------------------------------

combinations = [
    (row["Image"], row["Method"])
    for row in rows
]

duplicate_count = (
    len(combinations) - len(set(combinations))
)

print("\nDuplicate image-method records:", duplicate_count)

# --------------------------------------------------
# 6. CHECK MISSING METHODS
# --------------------------------------------------

grouped = defaultdict(set)

for row in rows:
    grouped[row["Image"]].add(row["Method"])

expected_methods = {"Fourier", "PDE", "SVD"}

incomplete_images = []

for image, methods in grouped.items():

    if methods != expected_methods:
        incomplete_images.append(image)

print(
    "Images missing one or more methods:",
    len(incomplete_images)
)

# --------------------------------------------------
# 7. CHECK MISSING OR INVALID METRICS
# --------------------------------------------------

invalid_rows = []

for row in rows:

    try:
        mse = float(row["MSE"])
        psnr = float(row["PSNR"])
        ssim = float(row["SSIM"])

        if not (
            mse >= 0
            and mse < float("inf")
            and psnr == psnr
            and abs(psnr) < float("inf")
            and 0 <= ssim <= 1
        ):
            invalid_rows.append(row["Image"])

    except (ValueError, TypeError, KeyError):
        invalid_rows.append(row["Image"])

print("Invalid metric records:", len(invalid_rows))

# --------------------------------------------------
# 8. FINAL VERIFICATION
# --------------------------------------------------

print("\nFINAL VERIFICATION")
print("-" * 55)

if (
    len(rows) == 34044
    and len(images) == 11348
    and method_counts["Fourier"] == 11348
    and method_counts["PDE"] == 11348
    and method_counts["SVD"] == 11348
    and duplicate_count == 0
    and len(incomplete_images) == 0
    and len(invalid_rows) == 0
):

    print("SUCCESS! All verification checks passed.")
    print("All 11,348 images have three valid results.")

else:

    print("WARNING! Some verification checks failed.")

    if incomplete_images:
        print("\nIncomplete images:", incomplete_images[:10])

    if invalid_rows:
        print("\nInvalid records:", invalid_rows[:10])

print("\nVerification completed.")
