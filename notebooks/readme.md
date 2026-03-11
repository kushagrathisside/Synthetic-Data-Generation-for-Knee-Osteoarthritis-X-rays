# Notebooks Folder

The `notebooks/` directory is intended for exploratory analysis and visualization related to the project.

Although the core pipeline in this repository is implemented using Python scripts inside the `src/` directory, this folder provides a convenient place to create **Jupyter notebooks** for experimentation, analysis, and visualization.

---

## Purpose

The notebooks in this directory can be used to:

* visualize dataset samples
* explore image preprocessing steps
* test image enhancement techniques
* inspect generated images
* perform quick experiments without modifying the training pipeline

These notebooks are optional and are primarily meant for **interactive exploration and debugging**.

---

## Typical Usage

A user can create notebooks here to visualize the preprocessing techniques implemented in:

```id="notebook_src"
src/enhancements.py
src/preprocessing.py
src/dataset.py
```

For example, you may want to visualize how different enhancement methods affect knee X-ray images.

---

## Example Notebook Experiments

Possible notebook experiments include:

### 1. Dataset Visualization

Display random samples from each KL grade to understand dataset distribution.

Example:

```id="notebook_example_1"
from dataset import KneeDataset
import matplotlib.pyplot as plt

dataset = KneeDataset("data/raw/train")

img, label = dataset[0]

plt.imshow(img.squeeze(), cmap="gray")
plt.title(f"KL Grade: {label}")
plt.show()
```

---

### 2. Image Enhancement Visualization

Compare different preprocessing techniques applied to the same image.

Techniques implemented in this project include:

* Histogram Equalization
* CLAHE
* Gaussian Denoising
* Sharpening
* Unsharp Masking

Example comparison workflow:

```id="notebook_example_2"
from enhancements import clahe_enhancement, histogram_equalization
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("sample_xray.png", 0)

clahe = clahe_enhancement(img)
hist = histogram_equalization(img)

plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
plt.imshow(img, cmap="gray")
plt.title("Original")

plt.subplot(1,3,2)
plt.imshow(clahe, cmap="gray")
plt.title("CLAHE")

plt.subplot(1,3,3)
plt.imshow(hist, cmap="gray")
plt.title("Histogram Equalization")

plt.show()
```

---

### 3. Generated Image Inspection

Notebooks can also be used to inspect outputs stored in:

```id="notebook_generated"
experiments/<experiment_name>/images/
```

This makes it easier to visually track generator improvements during training.

---

## Suggested Notebook Structure

Example structure for this directory:

```id="notebook_structure"
notebooks/
├── dataset_visualization.ipynb
├── preprocessing_visualization.ipynb
└── generated_samples_analysis.ipynb
```

---

## Notes

* Notebooks are **optional** and are not required to run the main training scripts.
* They are useful for **interactive experimentation and visualization**.
* Avoid committing very large outputs or generated images inside notebooks when pushing to GitHub.
