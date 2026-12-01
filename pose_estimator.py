import cv2

file_name = 'flexoes.mp4'

cap = cv2.VideoCapture(filename=file_name)

while (cap.isOpened()):
    ret, frame = cap.read()
    if ret:
        frame = cv2.resize(frame, None, fx=0.3, fy=0.3)
        
        cv2.imshow('Video', frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()