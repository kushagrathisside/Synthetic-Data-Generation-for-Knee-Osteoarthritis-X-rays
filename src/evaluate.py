import cv2
import os
from skimage.metrics import structural_similarity as ssim
import numpy as np


def compute_ssim(real_dir,fake_dir):

    real_files = os.listdir(real_dir)
    fake_files = os.listdir(fake_dir)

    scores = []

    for r,f in zip(real_files,fake_files):

        real = cv2.imread(os.path.join(real_dir,r),0)
        fake = cv2.imread(os.path.join(fake_dir,f),0)

        real = cv2.resize(real,(256,256))
        fake = cv2.resize(fake,(256,256))

        score = ssim(real,fake)

        scores.append(score)

    print("Mean SSIM:",np.mean(scores))