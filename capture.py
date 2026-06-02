import cv2
import os

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

student_id = input("Enter Student ID: ")

path = f"dataset/{student_id}"
os.makedirs(path, exist_ok=True)

cam = cv2.VideoCapture(0)

count = 0

while True:
    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        count += 1

        face = gray[y:y+h, x:x+w]

        cv2.imwrite(
            f"{path}/{count}.jpg",
            face
        )

        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)

    cv2.imshow("Register Face", img)

    k = cv2.waitKey(100)

    if k == 27 or count >= 100:
        break
    

cam.release()
cv2.destroyAllWindows()