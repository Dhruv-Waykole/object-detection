OBJECT DETECTION :-

Focuses on detecting pedestrians, vehicles and possible road hazards using YOLO26n model.
The model was fine tuned on a custom subset of the COCO dataset.
Training medium: Google Colab with GPU acceleration.
The testing was done using python in VScode.
It accepts images and video clips, it draws bounding boxes around the detected objects with a confidence score, and also displays a FPS counter.

Training configuration -
Pretrained Model : yolo26n.pt 
Epochs : 30 
Image Size : 640 x 640 
Batch Size : 32 
Trained Model : best.pt

The dataset consists of the following object classes:

| Class ID | Object Class |

0 : Person 
1 : Bicycle 
2 : Car 
3 : Motorcycle 
4 : Bus 
5 : Truck 
6 : Traffic Light 
7 : Stop Sign 
8 : Dog 
9 : Cow 

