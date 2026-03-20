import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def get_image(file_name):
    path = Path(__file__).parent / file_name
    image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError("Image not found at given path.")

    # Scale image
    return cv.resize(image, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST)

def find_edges(image):
    return cv.Canny(image, 100, 200)

def compute_tls(x_vals, y_vals):
    # Mean center
    center_x = np.mean(x_vals)
    center_y = np.mean(y_vals)

    centered_points = np.vstack((x_vals - center_x, y_vals - center_y)).T

    # Singular Value Decomposition
    _, _, vt = np.linalg.svd(centered_points)

    direction = vt[0]
    dx, dy = direction[0], direction[1]

    slope = dy / dx if dx != 0 else np.inf
    angle = np.degrees(np.arctan(slope))

    return slope, angle, center_x, center_y

def plot_result(x_vals, y_vals, slope, angle, cx, cy):
    fig, ax = plt.subplots(figsize=(10, 7), dpi=100)

    ax.scatter(x_vals, y_vals, s=5, alpha=0.3, label="Detected Edges")

    # Line endpoints
    x_range = np.array([x_vals.min(), x_vals.max()])
    y_range = slope * (x_range - cx) + cy

    ax.plot(x_range, y_range, 'r-', linewidth=3,
            label=f'Best Fit (θ={angle:.2f}°)')

    ax.invert_yaxis()
    ax.set_title(f'TLS Line Fit (θ = {angle:.2f}°)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig("TLS_output.png", dpi=150)
    plt.show()

def main():
    try:
        img = get_image("crop.jpg")
        edge_img = find_edges(img)

        points = np.nonzero(edge_img)
        y_vals, x_vals = points[0].astype(float), points[1].astype(float)

        if x_vals.size < 2:
            print("Not enough edge points detected.")
            return

        m, theta, cx, cy = compute_tls(x_vals, y_vals)
        plot_result(x_vals, y_vals, m, theta, cx, cy)

        print(f"Slope = {m:.6f}")
        print(f"Angle = {theta:.2f} degrees")

    except Exception as err:
        print("Error:", err)

if __name__ == "__main__":
    main()