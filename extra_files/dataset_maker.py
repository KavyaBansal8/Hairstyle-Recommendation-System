import os
import cv2
import dlib
import numpy as np
import pandas as pd
import math

# Initialize face detector and shape predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def load_image(image_path):
    """Loads an image from a given path."""
    return cv2.imread(image_path)

def preprocess_image(img):
    """Preprocess the image for better landmark detection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)

def detect_faces_and_landmarks(gray):
    """Detects faces and landmarks in the grayscale image and returns a dictionary of landmark coordinates."""
    faces = detector(gray)
    landmarks_dict = {}
    if len(faces) == 0:
        return landmarks_dict, faces

    landmarks = predictor(gray, faces[0])
    for i in range(68):
        landmarks_dict[i] = (landmarks.part(i).x, landmarks.part(i).y)

    return landmarks_dict, faces

def detect_hairline(img, landmarks, forehead_y, x_forehead):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    forehead_region = hsv[forehead_y - 5:forehead_y + 5, x_forehead - 5:x_forehead + 5]
    mean_color = np.mean(forehead_region, axis=(0, 1))

    lower_skin = np.array([max(mean_color[0] - 15, 0), max(mean_color[1] - 50, 0), max(mean_color[2] - 50, 0)], dtype=np.uint8)
    upper_skin = np.array([min(mean_color[0] + 15, 180), min(mean_color[1] + 50, 255), min(mean_color[2] + 50, 255)], dtype=np.uint8)

    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    blurred_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
    edges = cv2.Canny(blurred_mask, 100, 200)

    for y in range(forehead_y, 0, -1):
        if edges[y, x_forehead] > 0:
            return y
    return forehead_y - 50

def add_hairline_to_landmarks(img, landmarks_dict):
    x_forehead = int((landmarks_dict[19][0] + landmarks_dict[24][0]) / 2)
    y_forehead = landmarks_dict[19][1] - 20
    y_hairline = detect_hairline(img, landmarks_dict, y_forehead, x_forehead)
    landmarks_dict[68] = (x_forehead, y_hairline)

def compute_feature_descriptor(landmarks_dict):
    def euclidean_distance(p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    F1 = euclidean_distance(landmarks_dict[8], landmarks_dict[68]) / euclidean_distance(landmarks_dict[0], landmarks_dict[16])
    F2 = euclidean_distance(landmarks_dict[4], landmarks_dict[12]) / euclidean_distance(landmarks_dict[0], landmarks_dict[16])
    F3 = euclidean_distance(landmarks_dict[8], landmarks_dict[57]) / euclidean_distance(landmarks_dict[4], landmarks_dict[12])

    chin_point = landmarks_dict[8]
    angles_F0_to_F7 = [math.degrees(math.atan2(chin_point[1] - landmarks_dict[i][1], chin_point[0] - landmarks_dict[i][0])) for i in range(8)]
    angles_F9_to_F16 = [math.degrees(math.atan2(chin_point[1] - landmarks_dict[i][1], chin_point[0] - landmarks_dict[i][0])) for i in range(9, 17)]

    return [F1, F2, F3] + angles_F0_to_F7 + angles_F9_to_F16

def process_images(folder_path):
    data = []
    column_names = ["Image_Name"] + [f"F{i}" for i in range(1, 20)] + ["Shape"]

    for filename in os.listdir(folder_path):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            image_path = os.path.join(folder_path, filename)
            image = load_image(image_path)
            pre_processed_image = preprocess_image(image)
            landmarks_dict, faces = detect_faces_and_landmarks(pre_processed_image)

            if landmarks_dict:
                add_hairline_to_landmarks(image, landmarks_dict)
                feature_vector = compute_feature_descriptor(landmarks_dict)

                shape_label = filename.split("_")[0]
                data.append([filename] + feature_vector + [shape_label])

    df = pd.DataFrame(data, columns=column_names)
    return df

if __name__ == "__main__":
    folder_path = "combined_dataset"
    df = process_images(folder_path)
    print(df.head())
    df.to_csv("features_dataset.csv", index=False)
