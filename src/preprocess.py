import cv2
import numpy as np
from skimage import measure


def extract_boundary_points(image_path, num_points=300, min_contour_length=50):

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load {image_path}")


    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)

    # Extract boundaries using marching squares
    contours = measure.find_contours(binary, 0.8)
    if len(contours) == 0:
        raise ValueError("No contours found!")

    # Sort contours by length
    contours = sorted(contours, key=len, reverse=True)

    # Keep contours that are long enough
    valid_contours = []
    for contour in contours:
        if len(contour) >= min_contour_length:
            num_pts = min(num_points, len(contour))
            idx = np.linspace(0, len(contour) - 1, num_pts).astype(int)
            sampled = contour[idx]

            x, y = sampled[:, 1], binary.shape[0] - sampled[:, 0]
            valid_contours.append((x, y))

    if not valid_contours:
        raise ValueError("No valid contours found!")

    return valid_contours



if __name__ == "__main__":
    contours = extract_boundary_points("../data/A.png")
    print(f"Found {len(contours)} contours")
    for i, (x, y) in enumerate(contours):
        print(f"Contour {i}: {len(x)} points")
        print(f"Contour {i}: {len(x)} points")