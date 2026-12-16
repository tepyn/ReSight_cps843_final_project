## Sources and licensing

1. Kan, P. (2025). *Trash Detection Dataset* (Version 1) [Data set]. Mendeley Data.
   https://doi.org/10.17632/z732f9pwxt.1 — licensed under CC BY 4.0
   (https://creativecommons.org/licenses/by/4.0/).
2. mariaqib. *HDPE and PET Bottle Plastic Waste* [Data set]. Kaggle.
   https://www.kaggle.com/datasets/mariaqib/hdpe-and-pet-bottle-plastic-waste
   Developed at the Electro-Mechanical Research Group Laboratory. Free to use;
   the authors request citation of their paper:
   TODO full paper citation (also add it to the report's references).

**Changes made:** The Mendely and Kaggle datasets by Kan and Maria respectively, were used in the Machine Learning data processing. Each dataset underwent thorough processing and merged into a single 4 class dataset (HDPE, PET, Cardboard, Paper). Firstly, the Kaggle dataset were initally provided as Pascal VOL notations, which were then converted into YOLO bounding box notations, whereas Mendely only had some data that required being converted. Unwanted data classes and images with mixed/non-targeted objects were also filtered out. Thus, the class IDs were standardized to HDPE = 0, PET = 1, Cardboard = 2, and Paper = 3.

The downloaded datasets' existing train/validation/tests splits were preserved, even after processing and combining both datasets into 1. Furthermore, filenames were also prefixed with the image's original dataset to prevent any potential conflicts, and any exact duplicates were also removed through SHA-256 hashing. The final combined dataset contains about 5226 images, 8283 annotated objects, divided into 3996 training, 695 validation, and 535 testing images.

**Dataset Preparation Scripts:** scripts/kaggleConvert.py, scripts/mendelyConvert.py, and scripts/combineDatasets.py

The combined dataset is not redistributed with this repository.
