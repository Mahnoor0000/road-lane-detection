import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def region_of_interest(img, vertices):
    # Create a black mask (same size as the input image)
    mask = np.zeros_like(img)

    # Define the color to fill the mask (white)
    match_mask_color = 255

    # Fill the ROI (polygon) with white color
    cv.fillPoly(mask, vertices, match_mask_color)

    # Perform bitwise AND to keep only the ROI region
    masked_image = cv.bitwise_and(img, mask)
    return masked_image


# Draws detected line segments on top of the image
def draw_the_lines(img, lines):
    # Make a copy of the original image
    img = np.copy(img)

    # Create a blank (black) image for drawing the lines
    blank_image = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)

    # Check and draw each detected line segment
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv.line(blank_image, (x1, y1), (x2, y2), (0, 255, 0), thickness=3)

    # Blend the line image with the original frame
    img = cv.addWeighted(img, 0.8, blank_image, 1, 0.0)
    return img

# Load and process a single image

img = cv.imread('solidWhiteRight.jpg')

# Convert the image to grayscale (simplifies edge detection)
grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)


print(img.shape)
height = img.shape[0]
width = img.shape[1]

# Define the polygonal region of interest (trapezoid)
region_of_interest_vertices = [
    (50, height),
    (width/2 - 100, height/2 + 50),
    (width/2 + 100, height/2 + 50),
    (width - 50, height)
]

# Convert image again to grayscale (OpenCV uses RGB sometimes)
grey_img = cv.cvtColor(img, cv.COLOR_RGB2GRAY)

# Apply Canny edge detection to highlight lane edges
canny_img = cv.Canny(grey_img, 40, 150)

# Display detected edges for visualization
cv.imshow('edge', canny_img)

# Mask the image to keep only the region of interest
cropped_image = region_of_interest(
    canny_img, np.array([region_of_interest_vertices], np.int32)
)

# Detect line segments using the Probabilistic Hough Line Transform
lines = cv.HoughLinesP(
    cropped_image,
    rho=3,                  # Distance resolution in pixels
    theta=np.pi/180,        # Angle resolution in radians
    threshold=50,           # Minimum votes to consider a line
    lines=np.array([]),
    minLineLength=100,      # Minimum length of line segment
    maxLineGap=150          # Maximum allowed gap between line segments
)

# Draw the detected lines on top of the original image
image_with_lines = draw_the_lines(img, lines)

# Display final result using matplotlib
plt.imshow(image_with_lines)
plt.show()
