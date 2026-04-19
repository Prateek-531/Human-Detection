# Motion-Based Human Detection (Background Subtraction) Detects moving humans

import cv2

cap = cv2.VideoCapture(0)

fgbg = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=False
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    fgmask = fgbg.apply(frame)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
    fgmask = cv2.GaussianBlur(fgmask, (5,5), 0)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 2000:  
            x, y, w, h = cv2.boundingRect(cnt)

            
            if h > w:
                cx = x + w // 2
                cy = y + h // 2

                
                duplicate = False
                for (px, py) in centers:
                    if abs(cx - px) < 50 and abs(cy - py) < 50:
                        duplicate = True
                        break

                if not duplicate:
                    centers.append((cx, cy))
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Motion Detection with mask", frame)
    cv2.imshow("Mask", fgmask)  

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()