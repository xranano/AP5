import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
from preprocess import extract_boundary_points


def run_experiments(image_path):

    contours = extract_boundary_points(image_path)
    x, y = contours[0]

    print(f"Using {len(x)} points from outer boundary")

    # Different smoothing parameters
    print("\nExperiment 1: Smoothing parameter effect")
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    smoothing_values = [0.0, 0.5, 5.0, 1000.0]

    for ax, s in zip(axes.flat, smoothing_values):
        plt.sca(ax)
        try:
            tck, _ = splprep([x, y], s=s, per=True)
            u_fine = np.linspace(0, 1, 1000)
            x_spline, y_spline = splev(u_fine, tck)

            ax.plot(x, y, "o", ms=2, alpha=0.5, label="Points")
            ax.plot(x_spline, y_spline, "-", lw=2, label=f"s={s}")
            ax.set_aspect("equal")
            ax.legend()
            ax.set_title(f"Smoothing = {s}")
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed\n{str(e)}",
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Smoothing = {s} (Failed)")

    plt.tight_layout()
    plt.show()

    # Different number of control points
    print("\nExperiment 2: Number of points effect")
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    point_counts = [10, 50, 100, 400]

    for ax, npts in zip(axes.flat, point_counts):
        plt.sca(ax)
        # Resample to different number of points
        actual_npts = min(npts, len(x))
        idx = np.linspace(0, len(x) - 1, actual_npts).astype(int)
        x_sub, y_sub = x[idx], y[idx]

        # Adjust spline degree if needed (need at least k+1 points)
        k = 3 if actual_npts > 10 else 1

        try:
            tck, _ = splprep([x_sub, y_sub], s=0.5, per=True, k=k)
            u_fine = np.linspace(0, 1, 1000)
            x_spline, y_spline = splev(u_fine, tck)

            ax.plot(x_sub, y_sub, "o", ms=3, alpha=0.5, label="Points")
            ax.plot(x_spline, y_spline, "-", lw=2, label=f"n={actual_npts}")
            ax.set_aspect("equal")
            ax.legend()
            ax.set_title(f"Number of Points = {actual_npts}")
        except ValueError as e:
            ax.text(0.5, 0.5, f"Failed with {actual_npts} points\n{str(e)}",
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Number of Points = {actual_npts} (Failed)")

    plt.tight_layout()
    plt.show()

    # Different spline degrees
    print("\nExperiment 3: Spline degree effect")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    degrees = [1, 3, 5]  # Linear, Cubic, Quintic

    for ax, k in zip(axes.flat, degrees):
        plt.sca(ax)
        try:
            # Check if we have enough points for this degree
            if len(x) > k + 1:
                tck, _ = splprep([x, y], s=0.5, per=True, k=k)
                u_fine = np.linspace(0, 1, 1000)
                x_spline, y_spline = splev(u_fine, tck)

                ax.plot(x, y, "o", ms=2, alpha=0.5, label="Points")
                ax.plot(x_spline, y_spline, "-", lw=2, label=f"degree={k}")
                ax.set_aspect("equal")
                ax.legend()
                ax.set_title(f"Spline Degree = {k}")
            else:
                ax.text(0.5, 0.5, f"Not enough points\nfor degree {k}",
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f"Spline Degree = {k} (Failed)")
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed\n{str(e)}",
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Spline Degree = {k} (Failed)")

    plt.tight_layout()
    plt.show()
