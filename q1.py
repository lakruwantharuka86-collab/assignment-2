import cv2
import matplotlib.pyplot as plt

def load_grayscale(path):
    image = cv2.imread(path, 0)
    if image is None:
        raise Exception("Cannot load image. Check file path.")
    return image

def detect_edges(image):
    lower_thresh = 300
    upper_thresh = 440
    return cv2.Canny(image, lower_thresh, upper_thresh)

def display_results(original, edge_img):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(original, cmap='gray')
    axes[0].set_title("Input Image")
    axes[0].axis('off')

    axes[1].imshow(edge_img, cmap='gray')
    axes[1].set_title("Edges Detected")
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()

# Main execution
image_path = "crop.jpg"
gray_img = load_grayscale(image_path)
edge_output = detect_edges(gray_img)
display_results(gray_img, edge_output)