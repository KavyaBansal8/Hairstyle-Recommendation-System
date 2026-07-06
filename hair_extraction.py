import cv2
import dlib
import numpy as np
import math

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

def extract_side_jaw_points(landmarks_dict):
    """Extract side jaw points from the landmarks dictionary (points 0 to 16)."""
    return [landmarks_dict[i] for i in range(0, 17)]

def compute_centroid(points):
    """Compute the centroid of a set of points."""
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    centroid = (sum(x_coords) / len(points), sum(y_coords) / len(points))
    return centroid

def calculate_distance(points1, points2):
    """Calculate the total distance between corresponding points in two sets."""
    return np.sum([np.linalg.norm(np.array(p1) - np.array(p2)) for p1, p2 in zip(points1, points2)])

def align_images(base_img, overlay_img, base_landmarks, overlay_landmarks):
    """Align the overlay image based on the side jaw points in the base image and overlay image."""
    # Extract the side jaw points (0 to 16)
    base_points = extract_side_jaw_points(base_landmarks)
    overlay_points = extract_side_jaw_points(overlay_landmarks)

    # Calculate the initial distance between the corresponding points in both images
    initial_distance = calculate_distance(base_points, overlay_points)

    # Try resizing the overlay image using different scaling factors and evaluate the total distance
    best_scale_factor = 1.0
    min_distance = initial_distance

    # Try several scale factors (e.g., from 0.5 to 2.0)
    for scale in np.arange(0.5, 2.1, 0.1):
        overlay_resized = cv2.resize(overlay_img, None, fx=scale, fy=scale)

        # Recalculate the landmarks after resizing
        overlay_resized_landmarks = [(int(p[0] * scale), int(p[1] * scale)) for p in overlay_points]

        # Calculate the distance between the resized overlay landmarks and the base landmarks
        distance = calculate_distance(base_points, overlay_resized_landmarks)

        # If this distance is the smallest, update the best scale factor
        if distance < min_distance:
            min_distance = distance
            best_scale_factor = scale

    # Resize the overlay image to the best scale factor
    overlay_resized = cv2.resize(overlay_img, None, fx=best_scale_factor, fy=best_scale_factor)

    # Recompute the resized overlay landmarks
    overlay_resized_landmarks = [(int(p[0] * best_scale_factor), int(p[1] * best_scale_factor)) for p in overlay_points]

    # Recompute the centroid for both sets of points
    base_centroid = compute_centroid(base_points)
    overlay_centroid = compute_centroid(overlay_resized_landmarks)

    # Calculate translation (shift) required to align the centroids
    translation_x = base_centroid[0] - overlay_centroid[0]
    translation_y = base_centroid[1] - overlay_centroid[1]

    # Apply translation
    translation_matrix = np.float32([[1, 0, translation_x], [0, 1, translation_y]])
    overlay_translated = cv2.warpAffine(overlay_resized, translation_matrix, (base_img.shape[1], base_img.shape[0]))

    return overlay_translated

def overlay_image(base_img, overlay_img, base_landmarks, overlay_landmarks, alpha=0.3):
    """Overlay the transformed image onto the base image with alpha blending."""
    # Align the overlay image based on landmarks
    aligned_overlay = align_images(base_img, overlay_img, base_landmarks, overlay_landmarks)

    # Ensure the overlay image is the same size as the base image
    overlay_resized = cv2.resize(aligned_overlay, (base_img.shape[1], base_img.shape[0]))

    # Alpha blending to make the overlay image light/transparent
    blended_image = cv2.addWeighted(base_img, 1 - alpha, overlay_resized, alpha, 0)

    return blended_image

def main():
    # Load the images
    base_image = cv2.imread("combined_dataset/heart_1.jpg")  # Base image
    overlay_image = cv2.imread("combined_dataset/heart_2.jpg")  # Image to overlay
    
    # Load face landmarks for both images
    base_landmarks_dict, _ = detect_faces_and_landmarks(cv2.cvtColor(base_image, cv2.COLOR_BGR2GRAY))
    overlay_landmarks_dict, _ = detect_faces_and_landmarks(cv2.cvtColor(overlay_image, cv2.COLOR_BGR2GRAY))

    if not base_landmarks_dict or not overlay_landmarks_dict:
        print("No landmarks detected in one or both images. Exiting.")
        return

    # Overlay the images based on landmarks and with alpha blending
    final_image = overlay_image(base_image, overlay_image, base_landmarks_dict, overlay_landmarks_dict, alpha=0.3)

    # Display the final image
    cv2.imshow("Overlayed Image", final_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
