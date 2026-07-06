# Dependancy for detecting hairline
# The flexibility in the range of the skin colour(lower and upper limit) could be changed to suit the use case.

import cv2
import numpy as np

def detect_hairline(img, landmarks, forehead_y, x_forehead):
    # Get the forehead midpoint for scanning upward
    y_forehead = forehead_y
    
    # Create a mask for the skin color range
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Calculate the mean HSV values in the forehead region
    forehead_region = hsv[y_forehead - 5:y_forehead + 5, x_forehead - 5:x_forehead + 5]
    mean_color = np.mean(forehead_region, axis=(0, 1))

    # Define a dynamic skin color range based on the forehead region's mean color
    lower_skin = np.array([max(mean_color[0] - 15, 0), max(mean_color[1] - 50, 0), max(mean_color[2] - 50, 0)], dtype=np.uint8)
    upper_skin = np.array([min(mean_color[0] + 15, 180), min(mean_color[1] + 50, 255), min(mean_color[2] + 50, 255)], dtype=np.uint8)

    # Create a mask for skin color range
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Apply Gaussian blur to the skin mask
    blurred_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)

    # Use Canny edge detection to find hairline edges
    edges = cv2.Canny(blurred_mask, 100, 200)

    # Scan upward from the forehead to detect where the skin ends (hairline)
    for y in range(y_forehead, 0, -1):  # Moving upward from the forehead
        if edges[y, x_forehead] > 0:  # Check for an edge (potential hairline)
            y_hairline = y
            break
    else:
        y_hairline = y_forehead - 50  # Default if no hairline is found

    return y_hairline
