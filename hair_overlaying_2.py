import cv2
import numpy as np
import pandas as pd
import cv2
import dlib
import numpy as np
import pandas as pd
import math
import joblib

# Load pre-trained models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def load_model(model_path):
    """Load and return a model."""
    return joblib.load(model_path)

def load_image(image_path):
    """Loads an image from a given path."""
    return cv2.imread(image_path)

def preprocess_image(img):
    """Preprocess the image for better landmark detection."""
    # Convert to grayscale
    pre_processed_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Histogram Equalization
    pre_processed_image = cv2.equalizeHist(pre_processed_image)

    return pre_processed_image

def detect_faces_and_landmarks(gray):
    """Detects faces and landmarks in the grayscale image and returns a dictionary of landmark coordinates."""
    faces = detector(gray)
    landmarks_dict = {}

    if len(faces) == 0:
        print("Face not detected.")
        return landmarks_dict, faces

    # Process only the first detected face
    landmarks = predictor(gray, faces[0])
    for i in range(68):
        x = landmarks.part(i).x
        y = landmarks.part(i).y
        landmarks_dict[i] = (x, y)

    return landmarks_dict, faces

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

def add_hairline_to_landmarks(img, landmarks_dict):
    """Detects hairline and adds it as the 68th point in landmarks_dict."""
    # Get midpoint between eyebrows for the forehead region
    x_forehead = int((landmarks_dict[19][0] + landmarks_dict[24][0]) / 2)
    y_forehead = landmarks_dict[19][1] - 20

    # Detect hairline and add it as the 68th point in landmarks_dict
    y_hairline = detect_hairline(img, landmarks_dict, y_forehead, x_forehead)
    landmarks_dict[68] = (x_forehead, y_hairline)

def draw_landmarks(img, landmarks_dict):
    """Draws all landmarks, including the hairline if present, on the image."""
    for i, (x, y) in landmarks_dict.items():
        cv2.circle(img, (x, y), 3, (0, 255, 0), -1)

    return img

def compute_feature_descriptor(landmarks_dict):
    """Computes a feature vector based on geometric features"""
    def euclidean_distance(p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    # Feature F1: Ratio of the height of a face to the width
    F1 = euclidean_distance(landmarks_dict[8], landmarks_dict[68]) / euclidean_distance(landmarks_dict[0], landmarks_dict[16])

    # Feature F2: Ratio of the distance between both sides of the jaws to the width of the face
    F2 = euclidean_distance(landmarks_dict[4], landmarks_dict[12]) / euclidean_distance(landmarks_dict[0], landmarks_dict[16])

    # Feature F3: Ratio of the distance between the chin and the bottom of the mouth to the distance between both sides of the jaws
    F3 = euclidean_distance(landmarks_dict[8], landmarks_dict[57]) / euclidean_distance(landmarks_dict[4], landmarks_dict[12])

    # Features F4 to F11: Angles between facial boundary and chin point for points 0 to 7
    chin_point = landmarks_dict[8]
    angles_F0_to_F7 = []
    for i in range(0, 8):
        point = landmarks_dict[i]
        angle = math.degrees(math.atan2(chin_point[1] - point[1], chin_point[0] - point[0]))
        angles_F0_to_F7.append(angle)

    # Features F12 to F19: Angles between facial boundary and chin point for points 9 to 16
    angles_F9_to_F16 = []
    for i in range(9, 17):
        point = landmarks_dict[i]
        angle = math.degrees(math.atan2(chin_point[1] - point[1], chin_point[0] - point[0]))
        angles_F9_to_F16.append(angle)

    # Combine all features into a single list
    feature_vector = [F1, F2, F3] + angles_F0_to_F7 + angles_F9_to_F16

    return feature_vector

def get_hair_color_from_region(img, hairline_landmark):
    """
    Samples a small region above the hairline (in the original image) and finds the darkest hair color.
    It goes 20 pixels above the hairline and samples a 10x10 region to find the darkest color.
    """
    # Define the region to sample (a small rectangle above the hairline)
    sample_height = 50  # Height of the region to sample
    sample_width = 50   # Width of the region to sample
    
    # Get hairline coordinates
    hairline_x, hairline_y = hairline_landmark
    
    # Move 20 pixels up from the hairline
    start_y = int(hairline_y) - 30  # 20 pixels up from the hairline
    start_x = int(hairline_x) - sample_width // 2  # Center the region horizontally around the hairline
    
    # Ensure the coordinates are within bounds
    start_x = max(0, start_x)
    start_y = max(0, start_y)
    
    # Extract the region from the image (10x10 region above the hairline)
    sampled_region = img[start_y:start_y + sample_height, start_x:start_x + sample_width]
    
    # Convert to grayscale to simplify finding the darkest pixel
    gray_region = cv2.cvtColor(sampled_region, cv2.COLOR_BGR2GRAY)
    
    # Find the index of the darkest pixel in the grayscale image (lowest intensity)
    min_val, _, min_loc, _ = cv2.minMaxLoc(gray_region)
    
    # Get the darkest pixel in the original BGR image using the min_loc (location of the darkest pixel)
    darkest_pixel = sampled_region[min_loc[1], min_loc[0]]  # BGR format
    
    return tuple(map(int, darkest_pixel))  # Return as a tuple of BGR values


def overlay_haircut(img, landmarks_dict, haircut_image_path, csv_file):
    """Overlays a hairstyle image onto the original image based on facial landmarks."""
    
    # Step 1: Extract the hairstyle name from the file path
    hairstyle_name = haircut_image_path.split('/')[-1].split('.')[0]  # Assuming image name without extension
    
    # Step 2: Load the hairstyle image in grayscale
    hairstyle_img = cv2.imread(haircut_image_path, cv2.IMREAD_GRAYSCALE)
    if hairstyle_img is None:
        print(f"Error: Unable to load hairstyle image from {haircut_image_path}")
        return img
    
    # Step 3: Load CSV file to get the hairstyle parameters
    hair_data = pd.read_csv(csv_file)
    # Find the row corresponding to the current hairstyle image name
    hair_info = hair_data[hair_data['Image_Name'] == hairstyle_name].iloc[0]
    hairline_x, hairline_y, hair_width = hair_info['hair_line_x'], hair_info['hair_line_y'], hair_info['width']
    
    # Step 4: Calculate head width based on landmarks
    head_width = abs(landmarks_dict[16][0] - landmarks_dict[0][0])
    
    # Step 5: Resize hairstyle image to match head width
    scale_factor = head_width / hair_width
    new_width = int(hairstyle_img.shape[1] * scale_factor)
    new_height = int(hairstyle_img.shape[0] * scale_factor)
    hairstyle_resized = cv2.resize(hairstyle_img, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
    
    # Step 6: Get the hair color from the region above the hairline
    hair_color = get_hair_color_from_region(img, landmarks_dict[68])
    
    # Step 7: Create a mask for the hair region (non-white pixels) in the hairstyle image
    hair_mask = hairstyle_resized != 255  # 255 is the white color in grayscale (indicating non-hair region)
    
    # Step 8: Convert the hairstyle image to BGR format for applying the hair color
    hairstyle_colored = cv2.cvtColor(hairstyle_resized, cv2.COLOR_GRAY2BGR)  # Convert to BGR

    # Step 9: Apply the detected hair color to the pixels in the mask
    hairstyle_colored[hair_mask] = hair_color  # Set the pixels corresponding to the mask to the hair color

    # Step 10: Calculate overlay position based on hairline landmarks
    overlay_x = landmarks_dict[68][0] - int(hairline_x * scale_factor)
    overlay_y = landmarks_dict[68][1] - int(hairline_y * scale_factor)
    
    # Step 11: Overlay the hairstyle (colored pixels) onto the original image
    for y in range(new_height):
        for x in range(new_width):
            if hair_mask[y, x]:  # Only overlay pixels that are part of the hair (mask is True)
                img_y = overlay_y + y
                img_x = overlay_x + x
            
                # Check bounds to avoid index errors
                if 0 <= img_y < img.shape[0] and 0 <= img_x < img.shape[1]:
                    img[img_y, img_x] = hairstyle_colored[y, x]  # Apply the colored pixel from hairstyle image

    return img

# Usage example in the main function
def main():
    # Load individual models (assuming paths and pre-existing code)
    scaler = load_model('scaler.pkl')
    pca = load_model('pca.pkl')
    svm_rbf_best = load_model('svm_rbf_best.pkl')

    # Load image
    image = load_image("extra_dataset/sample_gaury.jpg")
    pre_processed_image = preprocess_image(image)
    landmarks_dict, faces = detect_faces_and_landmarks(pre_processed_image)

    if not landmarks_dict:
        print("No landmarks detected. Exiting.")
        return
    
    # Add hairline to landmarks and draw them
    add_hairline_to_landmarks(image, landmarks_dict)

    # Overlay the haircut
    hair_suggestions_folder = "hair_suggestions_extracted_round/"
    csv_file = hair_suggestions_folder + "round_suggestions.csv"
    haircut_image_path = hair_suggestions_folder + "round_4.jpg" 

    #channels = cv2.split(image)
    #equalized_channels = [cv2.equalizeHist(channel) for channel in channels]
    #equalized_image = cv2.merge(equalized_channels)
    # Overlay the haircut image on top of the original image
    output_image = overlay_haircut(image, landmarks_dict, haircut_image_path, csv_file)

    # Display the output with haircut overlay
    cv2.imshow("Face with Hairstyle", output_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
