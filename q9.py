import cv2, numpy as np, matplotlib.pyplot as plt, os
from sklearn.linear_model import RANSACRegressor

# Load image safely
img_path = os.path.join(os.path.dirname(__file__), 'crop.jpg')
img = cv2.imread(img_path, 0)

if img is None:
    print("Error: Could not load image. Check the file path.")
else:
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    
    # ADJUSTED THRESHOLDS: 550/690 is too high for 8-bit images
    edges = cv2.Canny(img, 50, 150) 
    
    indices = np.where(edges != 0)
    x, y = indices[1], indices[0]

    # GUARD CLAUSE: Ensure we actually found edges
    if len(x) > 0:
        ransac = RANSACRegressor(random_state=42)
        X = x.reshape(-1, 1)
        ransac.fit(X, y)
        
        m = ransac.estimator_.coef_[0]
        intercept = ransac.estimator_.intercept_
        theta = np.degrees(np.arctan(m))
        
        # Plotting
        plt.figure(figsize=(12, 8), dpi=100)
        inlier = ransac.inlier_mask_
        plt.scatter(x[inlier], y[inlier], s=5, alpha=0.5, label='Inliers', c='blue')
        plt.scatter(x[~inlier], y[~inlier], s=5, alpha=0.3, label='Outliers', c='red')
        
        x_line = np.array([x.min(), x.max()])
        plt.plot(x_line, m*x_line + intercept, 'g-', linewidth=3, label='RANSAC Fit')
        
        plt.gca().invert_yaxis()
        plt.title(f'Q9-Q11: RANSAC θ={theta:.2f}°', fontsize=14)
        plt.legend()
        plt.savefig('Q9_Q10_Q11_RANSAC.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f'Slope:{m:.6f} θ:{theta:.2f}°')
    else:
        print("No edges detected. Try lowering the Canny thresholds further.")