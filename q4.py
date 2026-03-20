import cv2 as cv
import numpy as np
import os
import matplotlib.pyplot as plt

# Load image
img_path = os.path.join(os.path.dirname(__file__), 'crop.jpg')
img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError(f"Image not loaded. Check path: {img_path}")

# Resize
img = cv.resize(img, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST)

# FIXED: Use reasonable Canny thresholds
edges = cv.Canny(img, 50, 150)

# Debug: visualize edges
plt.imshow(edges, cmap='gray')
plt.title("Edge Image")
plt.axis('off')
plt.show()

# Get edge coordinates
indices = np.where(edges != 0)
x, y = indices[1], indices[0]

# Safety check
if len(x) < 50:
    raise ValueError("Too few edge points detected. Adjust Canny thresholds.")

# Least squares fit
A = np.vstack([x, np.ones(len(x))]).T
m, b = np.linalg.lstsq(A, y, rcond=None)[0]

# Convert slope to angle
theta = np.degrees(np.arctan(m))

print(f'Q4: Estimated crop field angle = {theta:.2f} degrees')
