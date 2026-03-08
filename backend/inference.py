# backend/inference.py
"""Image colorization inference utilities.

colorize_image(net, img_np) -> returns colorized RGB uint8 image
"""
import numpy as np
import cv2

def colorize_image(net, img_np):
    """Colorize a BGR image using the provided DNN `net`.

    Steps:
    1. Convert BGR -> RGB and normalize
    2. Convert RGB -> LAB and extract L channel
    3. Resize L to model input, subtract mean, forward through network
    4. Resize predicted ab channels back to original, merge with L, convert back to RGB

    Args:
        net: OpenCV DNN net loaded with colorization model.
        img_np: Input image in BGR format (as read by cv2).

    Returns:
        colorized: Colorized RGB image as uint8 (H,W,3)
    """
    # Convert BGR to RGB (OpenCV uses BGR by default)
    img_rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB).astype('float32') / 255.0
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)

    # Prepare L channel for the network
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50  # mean-centering as used by the original model

    # Forward pass
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    # Resize ab to match input image size
    ab = cv2.resize(ab, (img_rgb.shape[1], img_rgb.shape[0]))

    # Merge with original L channel (not the resized one)
    L_big = cv2.split(lab)[0]
    colorized_lab = np.concatenate((L_big[:, :, np.newaxis], ab), axis=2)

    # Convert LAB -> RGB
    colorized_rgb = cv2.cvtColor(colorized_lab, cv2.COLOR_LAB2RGB)
    colorized_rgb = np.clip(colorized_rgb, 0, 1)
    colorized_uint8 = (255 * colorized_rgb).astype('uint8')
    return colorized_uint8
