import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev


def fit_and_plot_spline(x, y, smoothing=5, label="Spline Fit", show=True, color=None):
    """Fit parametric B-spline and visualize compared to raw points."""
    tck, _ = splprep([x, y], s=smoothing, per=True, k=3)
    u_fine = np.linspace(0, 1, 1000)
    x_spline, y_spline = splev(u_fine, tck)

    if show:
        plt.plot(x, y, "o", ms=2, label="Boundary Points", alpha=0.5)
        if color:
            plt.plot(x_spline, y_spline, "-", lw=2, label=label, color=color)
        else:
            plt.plot(x_spline, y_spline, "-", lw=2, label=label)

    return tck, (x_spline, y_spline)


def fit_multiple_contours(contours, smoothing=5, title="Letter Fit"):
    plt.figure(figsize=(8, 8))
    colors = ['orange', 'blue', 'green', 'red']

    results = []
    for i, (x, y) in enumerate(contours):
        color = colors[i % len(colors)]
        label = f"Contour {i + 1}" if i > 0 else "Main Fit"
        tck, spline_pts = fit_and_plot_spline(
            x, y, smoothing=smoothing, label=label, show=True, color=color
        )
        results.append((tck, spline_pts))

    plt.axis("equal")
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.show()

    return results