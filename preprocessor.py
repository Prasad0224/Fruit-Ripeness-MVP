"""
preprocessor.py
Image preprocessing pipeline: Resize -> Denoise -> CLAHE -> Sharpen
Also provides central CV utilities (pil_to_cv, cv_to_pil) for the whole project.
"""

import cv2
import numpy as np
from PIL import Image
from skimage import exposure


def pil_to_cv(pil_img):
    """Canonical PIL (RGB) to OpenCV (BGR) converter."""
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv_to_pil(cv_img):
    """Canonical OpenCV (BGR) to PIL (RGB) converter."""
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def run_pipeline(pil_image):
    """
    Run preprocessing pipeline. Returns (steps list, final PIL image).
    steps: [{"name", "description", "image"}]
    """
    steps = []

    # Step 0: Original
    original = pil_image.convert("RGB")
    steps.append({
        "name": "Original",
        "description": "Raw uploaded image before any processing.",
        "image": original.copy()
    })

    # Step 1: Resize to 300x300 (PIL LANCZOS)
    resized = original.resize((300, 300), Image.LANCZOS)
    steps.append({
        "name": "Resize (300×300)",
        "description": "PIL LANCZOS resize to a standard 300×300 input size for consistent processing.",
        "image": resized.copy()
    })

    # Step 2: Denoise (Bilateral Filter)
    cv_img = pil_to_cv(resized)
    denoised = cv2.bilateralFilter(cv_img, d=9, sigmaColor=75, sigmaSpace=75)
    steps.append({
        "name": "Denoise (Bilateral)",
        "description": "Bilateral filtering reduces noise while perfectly preserving sharp edges, which is crucial for border-object detection.",
        "image": cv_to_pil(denoised)
    })

    # Step 3: CLAHE on L channel (OpenCV)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    clahe_img = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)
    steps.append({
        "name": "CLAHE Contrast",
        "description": "Adaptive histogram equalization on the L channel (LAB space). Enhances local contrast without over-saturating.",
        "image": cv_to_pil(clahe_img)
    })

    # Step 4: Sharpening kernel (OpenCV filter2D)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(clahe_img, -1, kernel)

    # Mild gamma correction via scikit-image
    rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    final_arr = (exposure.adjust_gamma(rgb, gamma=0.95) * 255).astype(np.uint8)
    final_pil = Image.fromarray(final_arr)

    steps.append({
        "name": "Sharpen + Gamma",
        "description": "3×3 Laplacian sharpening kernel (filter2D) + scikit-image gamma=0.95 correction for better color fidelity.",
        "image": final_pil.copy()
    })

    return steps, final_pil
