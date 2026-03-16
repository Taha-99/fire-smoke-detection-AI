import os

# Path to the labels directory
labels_dir = "D:/taha/fire_detection/datasets/train/labels"

# Remove duplicate annotations
for filename in os.listdir(labels_dir):
    if filename.endswith(".txt"):
        label_path = os.path.join(labels_dir, filename)

        with open(label_path, 'r') as f:
            lines = f.readlines()

        # Remove duplicates while preserving order
        unique_lines = []
        seen = set()
        for line in lines:
            if line not in seen:
                unique_lines.append(line)
                seen.add(line)

        # Write the cleaned content back to the file
        with open(label_path, 'w') as f:
            f.writelines(unique_lines)

print("Duplicate labels have been removed.")