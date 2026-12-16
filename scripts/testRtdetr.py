from pathlib import Path
from ultralytics import RTDETR

#Set project paths
projectDir = Path(__file__).resolve().parent.parent
modelPath = projectDir / "models" / "rtdetr" / "best.pt"
imageDir = projectDir / "datasets" / "combined" / "images" / "test"
outputDir = projectDir / "results" / "rtdetr" / "predictions"

#Load trained model
model = RTDETR(str(modelPath))

#Get sample images
imagePaths = sorted(imageDir.glob("*.jpg"))[:10]

#Run object detection
for imagePath in imagePaths:
    model.predict(
        source=str(imagePath),
        imgsz=640,
        conf=0.25,
        device="cpu",
        save=True,
        project=str(outputDir),
        name="sample",
        exist_ok=True
    )

print("RT-DETR predictions completed!")