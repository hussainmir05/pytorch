import os
import glob
import shutil

# Define the path to the main folder
main_folder_path = r'C:\Users\hussainmir05\Desktop\Material Recognization\joe\edge\Dataset\thermal'

# Define paths for the two new folders
img_folder_path = os.path.join(r"C:\Users\hussainmir05\Desktop\Material Recognization\dataset\joe\Valid\thermal")
img2_folder_path = os.path.join(r"C:\Users\hussainmir05\Desktop\Material Recognization\dataset\joe\Train\thermal")

# Create the folders if they don't exist
os.makedirs(img_folder_path, exist_ok=True)
os.makedirs(img2_folder_path, exist_ok=True)

# Use glob to find all image files (you can adjust the extensions as needed)
image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.gif', '*.bmp', '*.npy']
image_files = []
for ext in image_extensions:
    image_files.extend(glob.glob(os.path.join(main_folder_path, ext)))

# Initialize counters for each digit from 1 to 7
counters = {i: 0 for i in range(1, 8)}

# Extract the first letter of each image file name, convert to int if possible, and count them
for idx, image_file in enumerate(image_files):
    file_name = os.path.basename(image_file)
    first_letter = file_name[0]
    
    if first_letter.isdigit():
        digit = int(first_letter)
        if 1 <= digit <= 7:
            counters[digit] += 1

# Print the counts
for digit in range(1, 8):
    print(f"c{digit} =", counters[digit])

# Calculate the sum of all counts
total_sum = sum(digit * count for digit, count in counters.items())
print("Total sum of integers corresponding to the first letters if they are the same:", total_sum)

# Copy files to the appropriate folder based on the last digit
for image_file in image_files:
    file_name = os.path.basename(image_file)
    
    # Split the file name based on your instructions
    spl1 = file_name.split("\\")
    # spl2 = spl1[-1][:-4].split('_')
    spl2 = spl1[-1][:-4].split('-')
    
    # Take the last element of the list and convert to integer
    if spl2[-1].isdigit():
        last_digit = int(spl2[-1])
        if last_digit % 3 == 0:
            shutil.copy(image_file, img_folder_path)
        else:
            shutil.copy(image_file, img2_folder_path)
    else:
        # If the last element is not a digit, copy to img2 by default
        shutil.copy(image_file, img2_folder_path)

print("Files have been copied to the appropriate folders.")
