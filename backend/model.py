# backend/model.py
"""Load a pre-trained colorization model (Caffe) and prepare it for inference.
This module provides `load_colorization_model` which sets up the network with
the cluster centers (pts_in_hull) required by the model.
"""
import numpy as np
import cv2
import os

def load_colorization_model(proto_file, weights_file, pts_file):
    """Load the Caffe model and inject the cluster centers.

    Args:
        proto_file (str): Path to the .prototxt file.
        weights_file (str): Path to the .caffemodel file.
        pts_file (str): Path to the pts_in_hull.npy file (cluster centers).

    Returns:
        net: OpenCV DNN net ready for inference.
    """
    if not os.path.exists(proto_file) or not os.path.exists(weights_file) or not os.path.exists(pts_file):
        raise FileNotFoundError("One or more model files are missing. Place the prototxt, caffemodel and pts_in_hull.npy in the backend/ folder.")

    net = cv2.dnn.readNetFromCaffe(proto_file, weights_file)
    pts = np.load(pts_file)

    # The following layer names match the pre-trained colorization model
    class8 = net.getLayerId('class8_ab')
    conv8 = net.getLayerId('conv8_313_rh')

    # Prepare pts and assign to the layer blobs
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype('float32')]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype='float32')]

    return net
