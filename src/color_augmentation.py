"""LAB moment matching adapted from deepang-ai/EAT/src/CVCLoader.py."""
import cv2
import numpy as np


def eat_lab_transfer(image_bgr, reference_bgr):
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    reference = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean, std = image.mean((0, 1), keepdims=True), image.std((0, 1), keepdims=True)
    target_mean = reference.mean((0, 1), keepdims=True)
    target_std = reference.std((0, 1), keepdims=True)
    lab = (image - mean) / np.maximum(std, 1e-6) * target_std + target_mean
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
