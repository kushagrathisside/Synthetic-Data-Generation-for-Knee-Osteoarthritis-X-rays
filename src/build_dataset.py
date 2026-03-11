import os
from preprocessing import preprocess_dataset

RAW_PATH = "../data/raw"
PROCESSED_PATH = "../data/processed"


splits = ["train","val","test","auto_test"]


for split in splits:

    input_dir = os.path.join(RAW_PATH,split)
    output_dir = os.path.join(PROCESSED_PATH,split)

    preprocess_dataset(input_dir,output_dir)

print("Dataset preprocessing complete.")
