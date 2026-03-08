# frontend/app.py
"""Streamlit web UI for the AI Image Colorization Web App"""
import streamlit as st
import numpy as np
import cv2
import os
import sys

# Ensure backend can be imported when running from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.model import load_colorization_model
from backend.inference import colorize_image

st.set_page_config(page_title='AI Image Colorization Web App', layout='centered')
st.title('AI Image Colorization Web App')
st.write('Upload a grayscale image (jpg/png) and get a colorized result.')

uploaded_file = st.file_uploader('Choose an image...', type=['jpg', 'jpeg', 'png'])
if uploaded_file is not None:
    # Read image bytes and decode with OpenCV
    img_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_np = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    # Save uploaded to static/images
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'static', 'images'))
    os.makedirs(out_dir, exist_ok=True)
    input_img_path = os.path.join(out_dir, 'input.jpg')
    cv2.imwrite(input_img_path, img_np)

    # Load model files (placeholders included). Update paths if you have real files.
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend'))
    try:
        net = load_colorization_model(
            os.path.join(model_path, 'colorization_deploy_v2.prototxt'),
            os.path.join(model_path, 'colorization_release_v2.caffemodel'),
            os.path.join(model_path, 'pts_in_hull.npy')
        )
        colorized = colorize_image(net, img_np)
    except Exception as e:
        st.error(f'Failed to load model or run inference: {e}')
        st.info('Place the real model files in backend/ and re-run.')
        colorized = None

    st.write('### Original')
    st.image(img_np, channels='BGR', use_column_width=True)

    if colorized is not None:
        st.write('### Colorized')
        st.image(colorized, channels='RGB', use_column_width=True)
    else:
        st.write('No colorized output available (model missing or failed).')
