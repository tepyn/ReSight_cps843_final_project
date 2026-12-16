from pathlib import Path
import shutil

#Set dataset dirs
projectDir = Path(__file__).resolve().parent.parent
originalDir = projectDir / "datasets" / "original" / "mendeley_dataset"
processedDir = projectDir / "datasets" / "processed" / "mendeley_dataset"

#Define object classes
classNames = {
    1: 2,
    4: 3
}

#Find dataset splits
def findSplitDirs():
    splitDirs = {}

    for split in ["train", "valid", "test"]:
        matches = [folder for folder in originalDir.rglob(split) if folder.is_dir()]

        if len(matches) != 1:
            raise RuntimeError(f"Expected one {split} folder, found {len(matches)}")

        splitDirs[split] = matches[0]

    return splitDirs

#Convert labels to YOLO boxes
def convertLabels(labelPath):
    labels = []
    invalidCount = 0
    hasTarget = False
    hasOther = False

    for lineNumber, line in enumerate(labelPath.read_text(encoding="utf-8").splitlines(), 1):
        values = line.strip().split()

        if not values:
            continue

        try:
            classId = int(values[0])
            coords = [float(value) for value in values[1:]]

            #Check if image has target or other classes
            if classId in classNames:
                hasTarget = True
            else:
                hasOther = True
                continue

            #Check regular YOLO box format
            if len(coords) == 4:
                xCenter, yCenter, boxWidth, boxHeight = coords

                xmin = xCenter - boxWidth / 2
                xmax = xCenter + boxWidth / 2
                ymin = yCenter - boxHeight / 2
                ymax = yCenter + boxHeight / 2

            #Convert segmentation polygon to box
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xCoords = coords[0::2]
                yCoords = coords[1::2]

                xmin = min(xCoords)
                xmax = max(xCoords)
                ymin = min(yCoords)
                ymax = max(yCoords)

            else:
                raise ValueError("Invalid label format")

            #Check box coords
            if not (0 <= xmin < xmax <= 1 and 0 <= ymin < ymax <= 1):
                raise ValueError("Invalid box coords")

            xCenter = (xmin + xmax) / 2
            yCenter = (ymin + ymax) / 2
            boxWidth = xmax - xmin
            boxHeight = ymax - ymin

            newClassId = classNames[classId]

            labels.append(
                f"{newClassId} {xCenter:.6f} {yCenter:.6f} {boxWidth:.6f} {boxHeight:.6f}"
            )

        except (ValueError, IndexError) as error:
            print(f"Warning: {labelPath.name}, line {lineNumber}: {error}")
            invalidCount += 1

    return labels, hasTarget, hasOther, invalidCount

#Process train, val and test splits
def main():
    splitDirs = findSplitDirs()

    #Clear old processed output
    if processedDir.exists():
        shutil.rmtree(processedDir)

    totalInvalid = 0

    for split, splitDir in splitDirs.items():
        outputSplit = "val" if split == "valid" else split

        imageInput = splitDir / "images"
        labelInput = splitDir / "labels"
        imageOutput = processedDir / "images" / outputSplit
        labelOutput = processedDir / "labels" / outputSplit

        imageOutput.mkdir(parents=True, exist_ok=True)
        labelOutput.mkdir(parents=True, exist_ok=True)

        imageCount = 0
        objectCount = 0
        noTargetCount = 0
        mixedCount = 0
        missingCount = 0

        for imagePath in sorted(imageInput.glob("*.jpg")):
            labelPath = labelInput / f"{imagePath.stem}.txt"

            if not labelPath.exists():
                missingCount += 1
                continue

            labels, hasTarget, hasOther, invalidCount = convertLabels(labelPath)
            totalInvalid += invalidCount

            #Skip images without target classes
            if not hasTarget:
                noTargetCount += 1
                continue

            #Skip images with mixed classes
            if hasOther:
                mixedCount += 1
                continue

            #Skip images without valid labels
            if not labels:
                noTargetCount += 1
                continue

            shutil.copy2(imagePath, imageOutput / imagePath.name)

            outputPath = labelOutput / f"{imagePath.stem}.txt"
            outputPath.write_text("\n".join(labels) + "\n", encoding="utf-8")

            imageCount += 1
            objectCount += len(labels)

        print(f"\n{outputSplit}:")
        print(f"  Images kept: {imageCount}")
        print(f"  Objects kept: {objectCount}")
        print(f"  No target classes: {noTargetCount}")
        print(f"  Mixed classes: {mixedCount}")
        print(f"  Missing labels: {missingCount}")

    #Generate dataset YAML
    yamlPath = processedDir / "data.yaml"

    yamlPath.write_text(
        "path: " + processedDir.resolve().as_posix() + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 4\n"
        "names: ['HDPE', 'PET', 'CARDBOARD', 'PAPER']\n",
        encoding="utf-8"
    )

    print(f"\nInvalid annotations skipped: {totalInvalid}")
    print("Mendeley conversion completed successfully!")

if __name__ == "__main__":
    main()
