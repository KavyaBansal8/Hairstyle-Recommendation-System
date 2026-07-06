import cv2
import numpy as np
import dlib

# Load the image and the required files
image_path = 'extra_dataset/sample_gaury.jpg'  # Replace with your image path
image = cv2.imread(image_path)

# Initialize dlib detector and predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')

# Preprocess the image (Grayscale and Histogram Equalization)
def preprocess_image(img):
    pre_processed_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    pre_processed_image = cv2.equalizeHist(pre_processed_image)  # Histogram equalization
    return pre_processed_image

# Detect faces and landmarks in the image
def detect_faces_and_landmarks(gray):
    faces = detector(gray)
    landmarks_dict = {}
    
    if len(faces) == 0:
        print("Face not detected.")
        return landmarks_dict, faces

    landmarks = predictor(gray, faces[0])
    for i in range(68):
        x = landmarks.part(i).x
        y = landmarks.part(i).y
        landmarks_dict[i] = (x, y)
    
    return landmarks_dict, faces

# Detect the hairline from the forehead region
def detect_hairline(img, landmarks, forehead_y, x_forehead):
    y_forehead = forehead_y
    
    # Convert the image to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Calculate the mean color in the forehead region
    forehead_region = hsv[y_forehead - 5:y_forehead + 5, x_forehead - 5:x_forehead + 5]
    mean_color = np.mean(forehead_region, axis=(0, 1))

    # Define a skin color range based on the mean color in the forehead region
    lower_skin = np.array([max(mean_color[0] - 15, 0), max(mean_color[1] - 50, 0), max(mean_color[2] - 50, 0)], dtype=np.uint8)
    upper_skin = np.array([min(mean_color[0] + 15, 180), min(mean_color[1] + 50, 255), min(mean_color[2] + 50, 255)], dtype=np.uint8)

    # Create a skin mask using the calculated skin color range
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # Display the skin mask
    cv2.imshow("Skin Mask", skin_mask)

    # Apply Gaussian blur to the skin mask to smooth it
    blurred_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)

    # Display the blurred mask
    cv2.imshow("Blurred Skin Mask", blurred_mask)

    # Use Canny edge detection on the blurred mask to detect edges
    edges = cv2.Canny(blurred_mask, 100, 200)

    # Display the edges detected
    cv2.imshow("Canny Edges", edges)

    # Scan upward from the forehead to detect the hairline
    for y in range(y_forehead, 0, -1):  # Scan upwards from the forehead
        if edges[y, x_forehead] > 0:  # Check for an edge (potential hairline)
            y_hairline = y
            break
    else:
        y_hairline = y_forehead - 50  # Default if no hairline is found

    # Draw the detected hairline on the original image
    cv2.line(img, (x_forehead, y_hairline), (x_forehead, y_forehead), (0, 0, 255), 2)

    # Display the image with the detected hairline
    cv2.imshow("Hairline Detected", img)

    return y_hairline

def add_hairline_to_landmarks(img, landmarks_dict):
    """Detects hairline and adds it as the 68th point in landmarks_dict."""
    # Get midpoint between eyebrows for the forehead region
    x_forehead = int((landmarks_dict[19][0] + landmarks_dict[24][0]) / 2)
    y_forehead = landmarks_dict[19][1] - 20

    # Draw the midpoint between the eyebrows
    midpoint = (x_forehead, y_forehead)
    cv2.circle(img, midpoint, 2, (0, 255, 0), -1)
    cv2.putText(img, "Midpoint", (midpoint[0] + 10, midpoint[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Draw rectangle around the forehead region for color extraction
    forehead_width = 50
    forehead_height = 10
    cv2.rectangle(img, (x_forehead - forehead_width, y_forehead - forehead_height), 
                  (x_forehead + forehead_width, y_forehead + forehead_height), (0, 255, 0), 2)

    # Detect hairline and add it as the 68th point in landmarks_dict
    y_hairline = detect_hairline(img, landmarks_dict, y_forehead, x_forehead)
    landmarks_dict[68] = (x_forehead, y_hairline)

# Main execution
gray_image = preprocess_image(image)
landmarks, faces = detect_faces_and_landmarks(gray_image)

# Create a copy of the image for displaying each step
image_copy = image.copy()

# If face is detected, assume first landmark is the forehead center
if len(faces) > 0:
    add_hairline_to_landmarks(image_copy, landmarks)
    # Show the image with midpoint and forehead region marked
    cv2.imshow("Landmarks with Midpoint and Forehead Region", image_copy)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No face detected!")
