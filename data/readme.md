# Data Setup Instructions

This project uses the **Knee Osteoarthritis Dataset with Severity** available on Kaggle.

Because the dataset is hosted on Kaggle and subject to their licensing terms, the raw data **cannot be redistributed directly in this repository**. Users must download it from Kaggle and place it in the expected directory structure.

---

## 1. Download the Dataset

Download the dataset from Kaggle:

Dataset link:
https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity

You will need a Kaggle account to download the dataset.

Click **Download** on the Kaggle page and extract the archive.

---

## 2. Required Folder Structure

After downloading and extracting the dataset, organize the files as follows:

```
data/
└── raw/
    └── train/
        ├── 0/
        ├── 1/
        ├── 2/
        ├── 3/
        └── 4/
```

Each folder corresponds to a **Kellgren–Lawrence (KL) grade**:

| Folder | Description           |
| ------ | --------------------- |
| `0`    | KL Grade 0 – Normal   |
| `1`    | KL Grade 1 – Doubtful |
| `2`    | KL Grade 2 – Mild     |
| `3`    | KL Grade 3 – Moderate |
| `4`    | KL Grade 4 – Severe   |

All images should be placed inside the corresponding class folder.

---

## 3. Example

Example file layout:

```
data/raw/train/0/9005656L.png
data/raw/train/1/9030718L.png
data/raw/train/2/9045123R.png
data/raw/train/3/9052335R.png
data/raw/train/4/9218916L.png
```

---

## 4. Dataset Usage in This Project

The training pipeline automatically reads the dataset using:

```
src/dataset.py
```

The loader expects:

* grayscale knee X-ray images
* class folders named **0–4**
* images organized under `data/raw/train/`

No manual preprocessing is required; resizing, normalization, and optional image enhancement are handled automatically during training.

---

## 5. Dataset Statistics (Example)

Typical class distribution:

| KL Grade | Samples |
| -------- | ------- |
| 0        | ~2200   |
| 1        | ~1000   |
| 2        | ~1500   |
| 3        | ~750    |
| 4        | ~170    |

Class imbalance is handled during training using **weighted sampling**.

---

## 6. Kaggle CLI (Optional)

Alternatively, the dataset can be downloaded using the Kaggle CLI:

```
kaggle datasets download -d shashwatwork/knee-osteoarthritis-dataset-with-severity
```

After downloading, unzip and place the files into the folder structure described above.

---

## 7. Notes

* Do **not commit the dataset to GitHub**.
* Ensure the directory structure matches the expected format before running training scripts.

Once the dataset is correctly placed, training can be started with:

```
python src/train_conditional_wgan.py --data_dir data/raw/train
```
