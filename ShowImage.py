from ultralytics import YOLO
import cv2

model = YOLO('best.pt')
#model = YOLO('../ForFinal/yolo11n/weights/best.pt')
#model = YOLO('../ForFinal/Yolo11n/weights/best.pt')
#model = YOLO('../ForFinal/Yolo11s/weights/best.pt')
#model = YOLO('../ForFinal/Yolo11m/weights/best.pt')
#source = './datasets/test/images/'
source = './datasets/test/images/'
#source = './test.mp4'


results = model.predict(source, save=True)
names = model.names

t = 1
for r in results:
    im_array = r.plot()
    #im = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB) 
    cv2.imshow("YOLOv8 Predictions", im_array)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    for i, c in enumerate(r.boxes.cls):
        confidence = r.boxes.conf[i]  
        print('photo', t, f"{names[int(c)]}: {confidence:.5f}")  
        t = t + 1