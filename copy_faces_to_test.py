import os
import shutil
import random

source_dir = 'dataset/faces'
dest_dir = 'test_images'

if not os.path.exists(dest_dir):
    os.makedirs(dest_dir)

for person_name in os.listdir(source_dir):
    person_path = os.path.join(source_dir, person_name)
    if os.path.isdir(person_path):
        images = [img for img in os.listdir(person_path) if img.endswith(('.jpg', '.png'))]
        if images:
            chosen_image = random.choice(images)
            shutil.copy(os.path.join(person_path, chosen_image), os.path.join(dest_dir, f"{person_name}_{chosen_image}"))

print("✅ One image from each person copied to test_images folder.")
