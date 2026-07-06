import os
import shutil

# Define the base directory where the image folders are located
base_dir = r"C:\Users\rayaa\Desktop\testing python\cv_ml_project"  # Adjust this path as needed
folders = ['heart', 'oblong', 'oval', 'round', 'square']
combined_folder = os.path.join(base_dir, 'combined_dataset')

# Create the combined dataset folder if it doesn't exist
os.makedirs(combined_folder, exist_ok=True)

# Initialize a counter for each folder
for folder in folders:
    folder_path = os.path.join(base_dir, folder)
    
    # Check if the folder exists
    if os.path.exists(folder_path):
        # Get the list of image files in the folder
        images = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
        
        # Rename and copy images
        for i, image in enumerate(images, start=1):
            # Define the new name
            new_name = f"{folder}_{i}{os.path.splitext(image)[1]}"  # Keep the original extension
            src = os.path.join(folder_path, image)
            dst = os.path.join(combined_folder, new_name)
            
            # Copy the file to the combined dataset with the new name
            shutil.copy(src, dst)
            print(f"Copied: {src} to {dst}")
    else:
        print(f"Folder not found: {folder_path}")

print("All images have been renamed and copied to combined_dataset.")
