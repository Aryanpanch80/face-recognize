import cv2
import csv
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

students = {
    1: "Aryan",
    2: "Rahul",
    3: "Priya"
}

marked = []

cam = cv2.VideoCapture(0)

while True:

    ret, img = cam.read()
    

    if not ret:
        print("Failed to access camera")
        break

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    faces = faceCascade.detectMultiScale(
        gray,
        1.2,
        5
    )

    for (x,y,w,h) in faces:

        id, confidence = recognizer.predict(
            gray[y:y+h,x:x+w]
        )

        if confidence < 70:

            name = students.get(
                id,
                "Unknown"
            )

            cv2.putText(
                img,
                name,
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            if name not in marked:

                with open(
                    "attendance.csv",
                    "a",
                    newline=""
                ) as f:

                    writer = csv.writer(f)

                    writer.writerow([
                        name,
                        datetime.now()
                    ])

                marked.append(name)

        cv2.rectangle(
            img,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

    cv2.imshow("Attendance", img)

    key = cv2.waitKey(1) & 0xFF

    # ESC key
    if key == 27:
        break

    # X button pressed
    if cv2.getWindowProperty("Attendance", cv2.WND_PROP_VISIBLE) < 1:
        break


cam.release()
cv2.destroyAllWindows()