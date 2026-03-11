import os
import cv2
from enhancements import *


def preprocess_dataset(input_dir, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    for img_name in os.listdir(input_dir):

        path = os.path.join(input_dir, img_name)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        img = cv2.resize(img,(256,256))

        img = clahe_enhancement(img)

        img = gaussian_denoise(img)

        save_path = os.path.join(output_dir,img_name)

        cv2.imwrite(save_path,img)
