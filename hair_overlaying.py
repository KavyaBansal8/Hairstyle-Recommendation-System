import cv2
import numpy as np
import pandas as pd
import cv2
import dlib
import numpy as np
import pandas as pd
import math
import joblib
import os
import streamlit as st
import pandas as pd
import cv2
import os
from PIL import Image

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
    
    # Step 6: Calculate overlay position based on hairline landmarks
    overlay_x = landmarks_dict[68][0] - int(hairline_x * scale_factor)
    overlay_y = landmarks_dict[68][1] - int(hairline_y * scale_factor)
    
    # Step 7: Overlay the hairstyle (black pixels) onto the original image
    for y in range(new_height):
        for x in range(new_width):
            if hairstyle_resized[y, x] == 0:  # Only overlay where hairstyle image is black
                img_y = overlay_y + y
                img_x = overlay_x + x
                
                # Check bounds to avoid index errors
                if 0 <= img_y < img.shape[0] and 0 <= img_x < img.shape[1]:
                    img[img_y, img_x] = (0, 0, 0)  # Apply black pixel from hairstyle image

    return img

# Usage example in the main function
def main():
    st.title("Hairstyle Recommender")
    
    # Load individual models (assuming paths and pre-existing code)
    scaler = load_model('scaler.pkl')
    pca = load_model('pca.pkl')
    svm_rbf_best = load_model('svm_rbf_best.pkl')

    # Load the input face image
    image = load_image("extra_dataset/sample_harshita_1.jpg")
    pre_processed_image = preprocess_image(image)
    landmarks_dict, faces = detect_faces_and_landmarks(pre_processed_image)

    if not landmarks_dict:
        st.write("No landmarks detected. Exiting.")
        return

    # Predict face shape (replace with your own prediction logic)
    face_shape = "oblong"  # Replace with actual face shape prediction

    # Set folder path and CSV file based on the face shape
    hair_suggestions_folder = f"hair_suggestions_extracted_{face_shape}/"
    csv_file = os.path.join(hair_suggestions_folder, f"{face_shape}_suggestions.csv")
    hair_data = pd.read_csv(csv_file)

    # Add hairline to landmarks and draw them
    add_hairline_to_landmarks(image, landmarks_dict)

    # Dictionary to store images with hairstyle overlays
    overlaid_images = {}

    # Loop through each hairstyle image in the folder
    for _, row in hair_data.iterrows():
        hairstyle_name = row['Image_Name']
        haircut_image_path = os.path.join(hair_suggestions_folder, hairstyle_name + ".jpg")
        
        # Overlay the haircut image on top of the original image
        output_image = image.copy()  # Copy the original image for each hairstyle overlay
        output_image = overlay_haircut(output_image, landmarks_dict, haircut_image_path, csv_file)
        
        # Store the output image with hairstyle overlay in the dictionary
        overlaid_images[hairstyle_name] = output_image

    # Streamlit dropdown for hairstyle selection
    hairstyle_name = st.selectbox("Choose a hairstyle", list(overlaid_images.keys()))

    # Display the selected hairstyle image
    if hairstyle_name:
        selected_image = overlaid_images[hairstyle_name]
        st.image(selected_image,channels="BGR", caption=f"Hairstyle: {hairstyle_name}", use_column_width=True)

# Run the Streamlit app
if __name__ == "__main__":
    main()