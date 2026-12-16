from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

#Set dataset dirs
projectDir = Path(__file__).resolve().parent.parent
originalDir = projectDir / "datasets" / "original" / "kaggle_dataset"
processedDir = projectDir / "datasets" / "processed" / "kaggle_dataset"

#Define object classes
classNames = {
    "HDPE": 0,
    "PET": 1
}

#Find dataset splits
def findSplitDirs():
    splitDirs = {}

    for split in ["train", "val", "test"]:
        matches = [folder for folder in originalDir.rglob(split) if folder.is_dir()]

        if len(matches) != 1:
            raise RuntimeError(f"Expected one {split} folder, found {len(matches)}")

        splitDirs[split] = matches[0]

    return splitDirs

#Convert XML to YOLO format
def convertXml(xmlPath):
    tree = ET.parse(xmlPath)
    root = tree.getroot()

    imageWidth = int(root.findtext("size/width"))
    imageHeight = int(root.findtext("size/height"))

    if imageWidth <= 0 or imageHeight <= 0:
        raise ValueError(f"Invalid image dimensions in {xmlPath}")

    labels = []

    for obj in root.findall("object"):
        className = obj.findtext("name", "").strip().upper()

        #Ignore classes other than HDPE and PET
        if className not in classNames:
            continue

        classId = classNames[className]
        box = obj.find("bndbox")

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        if not (0 <= xmin < xmax <= imageWidth and 0 <= ymin < ymax <= imageHeight):
            raise ValueError(f"Invalid bounding box in {xmlPath}")

        xCenter = ((xmin + xmax) / 2) / imageWidth
        yCenter = ((ymin + ymax) / 2) / imageHeight
        boxWidth = (xmax - xmin) / imageWidth
        boxHeight = (ymax - ymin) / imageHeight

        labels.append(
            f"{classId} {xCenter:.6f} {yCenter:.6f} {boxWidth:.6f} {boxHeight:.6f}"
        )

    return labels

#Process train, val and test splits
def main():
    splitDirs = findSplitDirs()

    for split, splitDir in splitDirs.items():
        imageOutput = processedDir / "images" / split
        labelOutput = processedDir / "labels" / split

        imageOutput.mkdir(parents=True, exist_ok=True)
        labelOutput.mkdir(parents=True, exist_ok=True)

        imageCount = 0
        objectCount = 0
        skippedCount = 0

        for imagePath in sorted(splitDir.glob("*.jpg")):
            xmlPath = imagePath.with_suffix(".xml")

            if not xmlPath.exists():
                raise FileNotFoundError(f"Missing XML file for {imagePath.name}")

            labels = convertXml(xmlPath)

            #Skip images without HDPE or PET
            if not labels:
                skippedCount += 1
                continue

            shutil.copy2(imagePath, imageOutput / imagePath.name)

            labelPath = labelOutput / f"{imagePath.stem}.txt"
            labelPath.write_text("\n".join(labels) + "\n", encoding="utf-8")

            imageCount += 1
            objectCount += len(labels)

        print(f"{split}: {imageCount} images, {objectCount} objects, {skippedCount} skipped")

    #Generate dataset YAML
    yamlPath = processedDir / "data.yaml"

    yamlPath.write_text(
        "path: " + processedDir.resolve().as_posix() + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 2\n"
        "names: ['HDPE', 'PET']\n",
        encoding="utf-8"
    )

    print("Kaggle conversion completed successfully!")

if __name__ == "__main__":
    main()
