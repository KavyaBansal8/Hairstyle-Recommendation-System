import cv2
import numpy as np
import os
from matplotlib import pyplot as plt

# Load the image
image_path = 'hair_suggestions_extracted_square/square_1.jpg'
image = cv2.imread(image_path)

# Extract the filename from the path
filename = os.path.basename(image_path)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply a threshold range to capture different hair shades (adjust the values as needed)
lower_thresh, upper_thresh = 0, 70
hair_mask = cv2.inRange(gray, lower_thresh, upper_thresh)

# Apply the mask: set hair to black and background to white
hair_only = np.full_like(gray, 255)  # Create a white background
hair_only[hair_mask == 255] = 0  # Set hair pixels to black

# Resize the image to 256x256
# resized_hair = cv2.resize(hair_only, (2142, 2700))
resized_hair = hair_only
# Create the output folder if it doesn't exist
output_folder = 'hair_suggestions_extracted_square'
#os.makedirs(output_folder, exist_ok=True)

#Save the processed image in the specified folder with the same filename
output_path = os.path.join(output_folder, filename)
cv2.imwrite(output_path, resized_hair)

# Display the image
plt.imshow(resized_hair, cmap='gray')
plt.axis('off')
plt.show()
