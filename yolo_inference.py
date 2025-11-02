from ultralytics import YOLO

model = YOLO('model/model.pt')

results = model.predict(
    source='input/video.mp4',
    save=True,
    project='runs/detect',   # output folder root
    name='exp_video',        # subfolder name (optional)
    exist_ok=True            # overwrite existing folder
)
print (results[0])
print ("====================================================================")
for box in results[0].boxes:
    print (box)