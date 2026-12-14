import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

## create hand Landmarker 
base_options=python.BaseOptions(model_asset_path="hand_landmarker.task")
options=vision.HandLandmarkerOptions(base_options=base_options,num_hands=2,running_mode=vision.RunningMode.VIDEO)
hand_landmarker=vision.HandLandmarker.create_from_options(options)

## Open Webcam
capture=cv.VideoCapture(0)
frame_timestamp=0
while True:
    ret,frame=capture.read()
    if not ret:
        break

    frame=cv.flip(frame,1)
    rgb=cv.cvtColor(frame,cv.COLOR_BGR2RGB)


    ## convert to mediapipe image
    mp_image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)

    ## Detect Hands
    result=hand_landmarker.detect_for_video(mp_image,frame_timestamp)
    frame_timestamp+=1
    
    ## Draw Landmarks
    if result.hand_landmarks:
        for hand_landmarks,handedness in zip(result.hand_landmarks,result.handedness):
            hand_name=handedness[0].category_name  ## left hand or right hand

            if hand_name=="Left":
                hand_name="Right Hand"
            else:
                hand_name="Left Hand"        

            ## convert landmarks to pixels
            h,w,c=frame.shape
            for landmark in hand_landmarks:
                x=int(landmark.x * w)
                y=int(landmark .y *h)
                cv.circle(frame,(x,y),3,(0,0,255),-1)

                ## wrist position
                wrist=hand_landmarks[0]
                wrist_x=int(wrist.x *w)
                wrist_y=int(wrist.y *h)

                ## show right and left hand
                cv.putText(frame,hand_name,(wrist_x,wrist_y-10),cv.FONT_HERSHEY_PLAIN,1.5,(255,148,234),2)



        


    cv.imshow('Hand Detection',frame)
    if cv.waitKey(1) &0xFF==ord('d'):
        break



capture.release()
cv.destroyAllWindows()

