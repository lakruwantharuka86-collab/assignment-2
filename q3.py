import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import os

# Get path and load image
img_path = os.path.join(os.path.dirname(__file__), 'crop.jpg')
img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)

if img is None:
    print(f"Error: Could not load image at {img_path}")
else:
    img = cv.resize(img, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST)
    
    # Lowered thresholds: 550/690 is usually too high for 8-bit images
    edges = cv.Canny(img, 100, 200)

    indices = np.where(edges != 0)
    x, y = indices[1], indices[0]

    # CHECK: Ensure we actually found edges before fitting
    if len(x) > 0:
        # Calculate the least-squares-fit
        m, b = np.polyfit(x, y, 1)

        # Create the line for plotting
        x_fit = np.array([np.min(x), np.max(x)])
        y_fit = m * x_fit + b

        # Graphical Representation
        plt.figure(figsize=(6, 6))
        plt.scatter(x, y, s=1, c='blue', marker='.', label='Edge Points (Data)')
        plt.plot(x_fit, y_fit, color='red', linewidth=2, label=f'LS Fit: y={m:.2f}x+{b:.2f}')

        plt.gca().invert_yaxis() 
        plt.title('Least-Squares-Fit Line on Extracted Edges')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()

        print(f"Estimated Slope (m): {m}")
        print(f"Estimated Intercept (b): {b}")
    else:
        print("No edges detected. Try lowering the Canny thresholds or check your input image.")