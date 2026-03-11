import cv2
import numpy as np


def histogram_equalization(img):
    return cv2.equalizeHist(img)


def clahe_enhancement(img):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )
    return clahe.apply(img)


def gaussian_denoise(img):
    return cv2.GaussianBlur(img, (5,5), 0)


def sharpen(img):
    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])
    return cv2.filter2D(img, -1, kernel)


def unsharp_mask(img):

    gaussian = cv2.GaussianBlur(img,(9,9),10.0)

    return cv2.addWeighted(
        img,
        1.5,
        gaussian,
        -0.5,
        0
    )
