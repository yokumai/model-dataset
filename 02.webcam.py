# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 16:20:25 2024

@author: johnyam
"""

import cv2
from ultralytics import YOLO
model = YOLO('best.pt')
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    
    if success:
        results = model(frame)
        annotated_frame = results[0].plot()
        
        cv2.imshow("winname= g",annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


cap.release()
cv2.destroyAllWindows()
