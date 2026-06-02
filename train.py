import cv2
import numpy as np
from PIL import Image
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

for student_folder in os.listdir("dataset"):

    student_id = int(student_folder)

    folder_path = os.path.join(
        "dataset",
        student_folder
    )

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(
            folder_path,
            image_name
        )

        img = Image.open(image_path).convert('L')

        image_np = np.array(img, 'uint8')

        faces.append(image_np)
        ids.append(student_id)

recognizer.train(
    faces,
    np.array(ids)
)

os.makedirs("trainer", exist_ok=True)

recognizer.write(
    "trainer/trainer.yml"
)

print("Training Complete")