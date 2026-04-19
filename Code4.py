import cv2

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    # 🔥 More sensitive detection
    boxes, _ = hog.detectMultiScale(
        frame,
        winStride=(4, 4),   # smaller = better detection
        padding=(8, 8),
        scale=1.03        # lower = more accurate
    )

    count = 0

    for (x, y, w, h) in boxes:
        # 🔥 relaxed filter
        if w > 30 and h > 60:
            count += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(frame, f"People Count: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2)

    cv2.imshow("People Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()