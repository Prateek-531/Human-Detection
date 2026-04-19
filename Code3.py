# Intruder Detection (Motion + Image Capture)

import cv2

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

cap = cv2.VideoCapture(0)

alert = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    boxes, weights = hog.detectMultiScale(
        frame,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05
    )

    for (x, y, w, h) in boxes:
        if w > 50 and h > 100:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

            if not alert:
                print("🚨 Intruder Detected!")
                cv2.imwrite("intruder.jpg", frame)
                alert = True

    cv2.imshow("Intruder Detection", frame)

    if len(boxes) == 0:
        alert = False

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
