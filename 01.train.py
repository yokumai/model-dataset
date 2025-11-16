# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 15:59:25 2024

@author: johnyam
"""
import torch
import ultralytics
from ultralytics import YOLO
import multiprocessing

import os

if __name__ == '__main__':
    multiprocessing.freeze_support()
    model = YOLO('best.pt')
    #model = YOLO('yolo11n.yaml')
    #model = YOLO('C:/Users/johny/Pictures/YOLOv8/models/bestchangemodel.pt')
  
    results = model.train(
            data = "yaml/data.yaml",
            imgsz = 640,
            epochs = 50,
            patience = 20,
            batch = 32,
            project = 'yolov8_object_1',
            name = 'exp01'         ,

            fliplr=0.0,
)


#model = YOLO('C:/Users/johny/Pictures/YOLOv8/models/best11.pt')
#model = YOLO('yolo11n.yaml')
#model = YOLO('yolo11s.yaml')
#model = YOLO('yolo11m.yaml')






