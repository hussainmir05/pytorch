import os
import glob

# Define the path to the folder
# # folder_path = r'C:\Users\hussainmir05\Desktop\Material Recognization\joe\edge\Dataset\img'
# folder_path=r"C:\Users\hussainmir05\Desktop\Material Recognization\joe\edge\Dataset\thermal"
folder_path=fr"C:\Users\hussainmir05\Desktop\Material Recognization\joe\edge\Dataset\3dp"

# Use glob to find all image files (you can adjust the extensions as needed)
image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.gif', '*.bmp', '*.npy']
image_files = []
for ext in image_extensions:
    image_files.extend(glob.glob(os.path.join(folder_path, ext)))

# Initialize counters for each digit from 1 to 7
counters = {i: 0 for i in range(1, 8)}

# Extract the first letter of each image file name, convert to int if possible, and count them
for image_file in image_files:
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
print(210-136)