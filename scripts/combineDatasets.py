from pathlib import Path
from collections import Counter
import hashlib
import shutil

#Set dataset dirs
projectDir = Path(__file__).resolve().parent.parent
processedDir = projectDir / "datasets" / "processed"
combinedDir = projectDir / "datasets" / "combined"

#Define dataset sources
datasetDirs = {
    "kaggle": processedDir / "kaggle_dataset",
    "mendeley": processedDir / "mendeley_dataset"
}

#Define object classes
classNames = ["HDPE", "PET", "CARDBOARD", "PAPER"]

#Check image hash for duplicates
def getImageHash(imagePath):
    fileHash = hashlib.sha256()

    with imagePath.open("rb") as imageFile:
        for chunk in iter(lambda: imageFile.read(1024 * 1024), b""):
            fileHash.update(chunk)

    return fileHash.hexdigest()

#Check YOLO labels
def checkLabels(labelPath):
    classCounts = Counter()

    for lineNumber, line in enumerate(labelPath.read_text(encoding="utf-8").splitlines(), 1):
        values = line.strip().split()

        if len(values) != 5:
            raise ValueError(f"Invalid label in {labelPath}, line {lineNumber}")

        classId = int(values[0])
        xCenter, yCenter, boxWidth, boxHeight = map(float, values[1:])

        #Check class ID
        if classId < 0 or classId >= len(classNames):
            raise ValueError(f"Invalid class ID in {labelPath}")

        #Check normalized box coords
        xmin = xCenter - boxWidth / 2
        xmax = xCenter + boxWidth / 2
        ymin = yCenter - boxHeight / 2
        ymax = yCenter + boxHeight / 2

        tolerance = 0.000002

        if not (
            boxWidth > 0 and boxHeight > 0
            and xmin >= -tolerance and xmax <= 1 + tolerance
            and ymin >= -tolerance and ymax <= 1 + tolerance
        ):
            raise ValueError(f"Invalid box coords in {labelPath}")

        classCounts[classId] += 1

    return classCounts

#Combine processed datasets
def main():
    #Check source dataset folders
    for sourceName, sourceDir in datasetDirs.items():
        for split in ["train", "val", "test"]:
            for folderName in ["images", "labels"]:
                folderPath = sourceDir / folderName / split

                if not folderPath.is_dir():
                    raise FileNotFoundError(f"Missing folder: {folderPath}")

    #Clear old combined output
    if combinedDir.exists():
        shutil.rmtree(combinedDir)

    seenHashes = {}
    totalClasses = Counter()
    totalImages = 0
    totalDuplicates = 0

    #Process test and val first to avoid split leakage
    for split in ["test", "val", "train"]:
        imageOutput = combinedDir / "images" / split
        labelOutput = combinedDir / "labels" / split

        imageOutput.mkdir(parents=True, exist_ok=True)
        labelOutput.mkdir(parents=True, exist_ok=True)

        imageCount = 0
        duplicateCount = 0
        splitClasses = Counter()

        for sourceName, sourceDir in datasetDirs.items():
            imageInput = sourceDir / "images" / split
            labelInput = sourceDir / "labels" / split

            for imagePath in sorted(imageInput.glob("*.jpg")):
                labelPath = labelInput / f"{imagePath.stem}.txt"

                if not labelPath.exists():
                    raise FileNotFoundError(f"Missing label: {labelPath}")

                #Check labels before copying
                classCounts = checkLabels(labelPath)

                if not classCounts:
                    raise ValueError(f"Empty label: {labelPath}")

                #Skip exact duplicate images
                imageHash = getImageHash(imagePath)

                if imageHash in seenHashes:
                    duplicateCount += 1
                    continue

                seenHashes[imageHash] = split

                #Add source prefix to filenames
                outputName = f"{sourceName}_{imagePath.stem}"

                outputImage = imageOutput / f"{outputName}.jpg"
                outputLabel = labelOutput / f"{outputName}.txt"

                if outputImage.exists() or outputLabel.exists():
                    raise FileExistsError(f"Duplicate filename: {outputName}")

                shutil.copy2(imagePath, outputImage)
                shutil.copy2(labelPath, outputLabel)

                imageCount += 1
                splitClasses.update(classCounts)

        totalImages += imageCount
        totalDuplicates += duplicateCount
        totalClasses.update(splitClasses)

        print(f"{split}: {imageCount} images, {sum(splitClasses.values())} objects, {duplicateCount} duplicates skipped")

    #Generate final dataset YAML
    yamlPath = combinedDir / "data.yaml"

    yamlPath.write_text(
        "path: " + combinedDir.resolve().as_posix() + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 4\n"
        "names: ['HDPE', 'PET', 'CARDBOARD', 'PAPER']\n",
        encoding="utf-8"
    )

    #Print final dataset summary
    print("\nFinal class counts:")

    for classId, className in enumerate(classNames):
        print(f"{className}: {totalClasses[classId]} objects")

    print(f"\nTotal images: {totalImages}")
    print(f"Total objects: {sum(totalClasses.values())}")
    print(f"Duplicates skipped: {totalDuplicates}")
    print("Dataset combination completed successfully!")

if __name__ == "__main__":
    main()
