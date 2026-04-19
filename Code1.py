import cv2

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

cap = cv2.VideoCapture(0)
prev = []

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.resize(frame, (640, 480))

    boxes, _ = hog.detectMultiScale(frame, winStride=(4,4), scale=1.08)

    curr = []
    for (x,y,w,h) in boxes:
        if w < 30 or h < 60: continue

        for (px,py,pw,ph) in prev:
            if abs(x-px)<60 and abs(y-py)<60:
                x,y = int((x+px)/2), int((y+py)/2)
                break

        curr.append((x,y,w,h))
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    prev = curr

    cv2.imshow("Human Detection", frame)
    if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()