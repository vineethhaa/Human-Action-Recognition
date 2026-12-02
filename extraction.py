import os
import shutil

# Path to the original folder that contains all the action class folders
source_folder = r'C:\Users\User\Downloads\HMDB_dataset'

# Path to the new folder where the specific action class folders will be saved
destination_folder = r'C:\Users\User\Desktop\HMDB'

# List of folder names that you want to extract
folders_to_extract = [
    'walk', 'climb', 'sit', 'dive', 'pushup', 'jump', 'turn', 'climb_stairs',
    'somersault', 'pullup', 'cartwheel', 'wave', 'stand', 'clap', 'run',
    'fall_floor', 'flic_flac', 'situp', 'handstand'
]

# Create the destination folder if it doesn't exist
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)

# Loop through the list of folders to extract
for folder_name in folders_to_extract:
    # Define the full path of the source folder and the destination folder
    source_path = os.path.join(source_folder, folder_name)
    destination_path = os.path.join(destination_folder, folder_name)

    # Check if the folder exists in the source directory
    if os.path.exists(source_path):
        # Copy the folder from source to destination
        shutil.copytree(source_path, destination_path)
        print(f"Copied {folder_name} to the new folder.")
    else:
        print(f"Folder {folder_name} not found in the source folder.")

print("Extraction completed.")
