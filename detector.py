"""
detector.py
High-Precision Detection (V6.0).

Optimised for Shape Analysis:
- Tightly-bound ROI for accurate aspect ratio calculation.
- Improved morphology to ensure edges aren't "eaten" by the mask.
- Utilizes GrabCut for highly robust, orientation-invariant foreground extraction.
"""

import cv2
import numpy as np
from PIL import Image
from preprocessor import pil_to_cv, cv_to_pil


def detect_fruit_region(pil_image):
    cv_img = pil_to_cv(pil_image)
    h, w = cv_img.shape[:2]
    
    # Initialize mask and background/foreground models for GrabCut
    mask = np.zeros((h, w), np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    
    # Define a rectangle covering the central 90% of the image
    margin_x = int(w * 0.05)
    margin_y = int(h * 0.05)
    rect = (margin_x, margin_y, w - 2*margin_x, h - 2*margin_y)
    
    # Apply GrabCut (Iter count reduced from 5 to 3 for massive speed gain while retaining quality)
    try:
        cv2.grabCut(cv_img, mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
        # Modify mask: where it's 2 (pr_bgd) or 0 (bgd), make it 0. Otherwise 1
        mask_binary = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
        
        # Perform morphology to clean up holes and noisy edges
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_OPEN, k, iterations=1)
        mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, k, iterations=2)
    except:
        # Fallback if GrabCut fails entirely
        mask_binary = np.zeros((h, w), np.uint8)
    
    # Find contours from the GrabCut mask
    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = h * w
    valid_cnts = [c for c in contours if 0.005 * img_area < cv2.contourArea(c) < 0.99 * img_area]

    if not valid_cnts:
        # Emergency center crop fallback
        pad = int(min(h, w) * 0.05)
        bbox = (pad, pad, w - 2*pad, h - 2*pad)
        res_img = cv_img.copy()
        cv2.rectangle(res_img, (pad, pad), (w-pad, h-pad), (0, 165, 255), 2)
        fallback_mask = np.zeros((h, w), dtype=np.uint8)
        fallback_mask[pad:h-pad, pad:w-pad] = 255
        return cv_to_pil(res_img), [cv_to_pil(cv_img[pad:h-pad, pad:w-pad])], [bbox], Image.fromarray(fallback_mask), 1

    # SURGICAL VISUALIZATION AND CROP ARRAY GENERATION
    res_img = cv_img.copy()
    crops_pil = []
    bboxes = []
    
    for cnt in valid_cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        bboxes.append((x, y, bw, bh))
        cv2.drawContours(res_img, [cnt], -1, (0, 200, 255), 3)
        cv2.rectangle(res_img, (x, y), (x+bw, y+bh), (0, 220, 80), 2)
        
        # TIGHT CROP for shape descriptors
        crop_bgr = cv_img[y:y+bh, x:x+bw]
        crops_pil.append(cv_to_pil(crop_bgr))
        
    vis_mask = mask_binary * 255
    
    # return original UI compatible response: display image, list(crops), list(boxes)
    # The length of valid_cnts represents the number of distinct pieces of fruit
    return cv_to_pil(res_img), crops_pil, bboxes, Image.fromarray(vis_mask), len(valid_cnts)
