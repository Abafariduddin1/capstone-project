import cv2
video = cv2.VideoCapture("L.12/cats.mp4")
classifier = cv2.CascadeClassifier("L.12/haarcascade_frontalcatface.xml")

while True:
    bval,pixels = video.read()
    gray = cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
    cats = classifier.detectMultiScale(gray)
    for x,y,w,h in cats:
        cv2.rectangle(pixels,(x,y),(x+w,y+h),(0,0,255),5)
    cv2.imshow("Video",pixels)      
    if cv2.waitKey(33) == 113:
        break
cv2.destroyAllWindows()  

