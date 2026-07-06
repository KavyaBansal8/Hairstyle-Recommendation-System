import cv2
import numpy as np
import pandas as pd
import dlib
import math
import joblib
import streamlit as st
import os
from PIL import Image
from sklearn.neighbors import NearestNeighbors

# Resolve every relative path (models, datasets, CSVs) against this file's
# directory so the app works no matter which directory Streamlit is launched
# from.
os.chdir(os.path.dirname(os.path.abspath(__file__)))


@st.cache_resource
def get_face_tools():
    """Load the dlib detector + 68-point predictor once and cache them.

    Without caching these are rebuilt on every Streamlit rerun, which reloads
    the ~100 MB landmark file on each interaction.
    """
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    return detector, predictor


detector, predictor = get_face_tools()


@st.cache_resource
def load_model(model_path):
    """Load and return a model (cached across reruns)."""
    return joblib.load(model_path)

def preprocess_image(img):
    """Preprocess the image for better landmark detection."""
    # Convert to grayscale
    pre_processed_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    #clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    #pre_processed_image = clahe.apply(pre_processed_image)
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

    h, w = img.shape[:2]
    # Keep the scan column inside the image.
    x_forehead = min(max(x_forehead, 0), w - 1)
    y_forehead = min(max(y_forehead, 0), h - 1)

    # Create a mask for the skin color range
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Calculate the mean HSV values in the forehead region (clamped to bounds)
    y0, y1 = max(y_forehead - 5, 0), min(y_forehead + 5, h)
    x0, x1 = max(x_forehead - 5, 0), min(x_forehead + 5, w)
    forehead_region = hsv[y0:y1, x0:x1]
    if forehead_region.size == 0:
        return max(y_forehead - 50, 0)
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
        y_hairline = max(y_forehead - 50, 0)  # Default if no hairline is found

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

    # Step 1: Extract the hairstyle name from the file path (OS-independent)
    hairstyle_name = os.path.splitext(os.path.basename(haircut_image_path))[0]

    # Step 2: Load the hairstyle image in grayscale
    hairstyle_img = cv2.imread(haircut_image_path, cv2.IMREAD_GRAYSCALE)
    if hairstyle_img is None:
        print(f"Error: Unable to load hairstyle image from {haircut_image_path}")
        return img

    # Step 3: Load CSV file to get the hairstyle parameters
    hair_data = pd.read_csv(csv_file)
    # Find the row corresponding to the current hairstyle image name
    match = hair_data[hair_data['Image_Name'] == hairstyle_name]
    if match.empty:
        print(f"Error: No parameters found for '{hairstyle_name}' in {csv_file}")
        return img
    hair_info = match.iloc[0]
    hairline_x, hairline_y, hair_width = hair_info['hair_line_x'], hair_info['hair_line_y'], hair_info['width']

    if hair_width == 0:
        print(f"Error: Invalid (zero) hair width for '{hairstyle_name}'")
        return img

    # Step 4: Calculate head width based on landmarks
    head_width = abs(landmarks_dict[16][0] - landmarks_dict[0][0])

    # Step 5: Resize hairstyle image to match head width
    scale_factor = head_width / hair_width
    new_width = max(int(hairstyle_img.shape[1] * scale_factor), 1)
    new_height = max(int(hairstyle_img.shape[0] * scale_factor), 1)
    hairstyle_resized = cv2.resize(hairstyle_img, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

    # Step 6: Calculate overlay position based on hairline landmarks
    overlay_x = landmarks_dict[68][0] - int(hairline_x * scale_factor)
    overlay_y = landmarks_dict[68][1] - int(hairline_y * scale_factor)

    # Step 7: Overlay the hairstyle (black pixels) onto the original image.
    # Vectorized: copy the overlapping region and paint the base image black
    # wherever the hairstyle image is black, instead of looping per pixel.
    h, w = img.shape[:2]

    # Destination window in the base image, clipped to its bounds.
    dst_y1, dst_x1 = max(overlay_y, 0), max(overlay_x, 0)
    dst_y2, dst_x2 = min(overlay_y + new_height, h), min(overlay_x + new_width, w)
    if dst_y2 <= dst_y1 or dst_x2 <= dst_x1:
        return img  # Hairstyle falls entirely outside the image

    # Matching source window in the (resized) hairstyle image.
    src_y1, src_x1 = dst_y1 - overlay_y, dst_x1 - overlay_x
    src_y2, src_x2 = src_y1 + (dst_y2 - dst_y1), src_x1 + (dst_x2 - dst_x1)

    hair_region = hairstyle_resized[src_y1:src_y2, src_x1:src_x2]
    black_mask = hair_region == 0  # Only overlay where hairstyle image is black
    img[dst_y1:dst_y2, dst_x1:dst_x2][black_mask] = (0, 0, 0)

    return img

def find_similar_images(feature_vector, predicted_class, csv_file, n_neighbors=5):
    # Load the dataset of feature vectors and classes
    data = pd.read_csv(csv_file)

    # Filter the dataset to only include rows of the predicted class
    class_data = data[data['Shape'] == predicted_class]

    if class_data.empty:
        print(f"No images found for class '{predicted_class}' in the dataset.")
        return []

    # Image names of this class
    image_names = class_data['Image_Name'].values

    scaler = load_model('scaler.pkl')

    feature_vectors = class_data.drop(columns=['Image_Name', 'Shape']).values

    scaled_feature_vectors = scaler.transform(feature_vectors)
    scaled_feature_vector = scaler.transform([feature_vector])

    # Never request more neighbors than we have samples for this class.
    n_neighbors = min(n_neighbors, len(class_data))

    # Initialize KNN model
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
    knn.fit(scaled_feature_vectors)

    # Find the nearest neighbors
    distances, indices = knn.kneighbors(scaled_feature_vector)

    # Get image names of the nearest neighbors
    similar_images = [image_names[idx] for idx in indices[0]]

    return similar_images

def main():
    st.title("Hair Style Recommendation System")

    # Load models
    scaler = load_model('scaler.pkl')
    pca = load_model('pca.pkl')
    svm_rbf_best = load_model('svm_rbf_best.pkl')

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        # Convert the uploaded file to an OpenCV image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Could not read the uploaded file as an image.")
            return

        st.image(image, channels="BGR", caption="Original Image")

        # Process image
        pre_processed_image = preprocess_image(image)
        landmarks_dict, faces = detect_faces_and_landmarks(pre_processed_image)

        if not landmarks_dict:
            st.write("No face/landmarks detected. Please try a clear, front-facing photo.")
            return

        # Add hairline to landmarks
        add_hairline_to_landmarks(image, landmarks_dict)
        landmarked_image = draw_landmarks(image.copy(), landmarks_dict)

        # Compute feature vector
        feature_vector = compute_feature_descriptor(landmarks_dict)

        # Step 1: Scale the features
        feature_vector_scaled = scaler.transform([feature_vector])

        # Step 2: Apply PCA
        feature_vector_pca = pca.transform(feature_vector_scaled)

        # Step 3: Use SVM for prediction
        prediction = svm_rbf_best.predict(feature_vector_pca)

        # Display images and results
        st.image(landmarked_image, channels="BGR", caption="Landmarked Image")
        st.write("Feature Vector:", feature_vector)
        st.markdown(f"## Predicted Shape: {prediction[0]}")

        face_shape = prediction[0]

        # Set folder path and CSV file based on the face shape
        hair_suggestions_folder = f"hair_suggestions_extracted_{face_shape}"
        csv_file = os.path.join(hair_suggestions_folder, f"{face_shape}_suggestions.csv")
        if not os.path.exists(csv_file):
            st.warning(f"No hairstyle suggestions available for shape '{face_shape}'.")
            return
        hair_data = pd.read_csv(csv_file)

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

        if overlaid_images:
            st.markdown("### Recommended hairstyles:")
            hairstyle_name = st.selectbox("Choose a hairstyle", list(overlaid_images.keys()))

            if hairstyle_name:
                selected_image = overlaid_images[hairstyle_name]
                st.image(selected_image, channels="BGR", caption=f"Hairstyle: {hairstyle_name}")

        similar_images = find_similar_images(feature_vector, face_shape, "features_dataset.csv", n_neighbors=5)
        print(similar_images)

        combined_dataset_folder = "combined_dataset"
        similar_image_paths = []

        # Iterate over the similar images list and construct the correct paths
        for image_name in similar_images:
            image_path = os.path.join(combined_dataset_folder, image_name)
            if os.path.exists(image_path):
                similar_image_paths.append(image_path)

        if similar_image_paths:
            st.markdown("### Based on KNN: Most Similar Face Shapes Identified from the Dataset:")

            indices = list(range(1, len(similar_image_paths) + 1))
            selected_index = st.selectbox("Choose an image by index", indices)

            if selected_index:
                selected_similar_image_path = similar_image_paths[selected_index - 1]
                similar_image = cv2.imread(selected_similar_image_path)
                if similar_image is not None:
                    st.image(similar_image, channels="BGR", caption=f"Similar Image: {os.path.basename(selected_similar_image_path)}")

if __name__ == "__main__":
    main()
