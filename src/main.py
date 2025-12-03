from preprocess import extract_boundary_points
from fit_splines import fit_and_plot_spline, fit_multiple_contours
from experiments import run_experiments
LETTERS = ["A.png", "N.png", "O.png"]


def main():
    for letter in LETTERS:
        img = f"../data/{letter}"
        print(f"\nProcessing {letter}...")

        # Extract all contours
        contours = extract_boundary_points(img, num_points=300)
        print(f"Found {len(contours)} contour(s)")

        # Fit splines to all contours
        fit_multiple_contours(contours, smoothing=10, title=f"Main Fit: {letter}")

    print("\nRunning experiments on A...")
    run_experiments("../data/n.png")




if __name__ == "__main__":
    main()