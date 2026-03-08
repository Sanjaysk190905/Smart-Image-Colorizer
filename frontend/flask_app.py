# frontend/flask_app.py
"""Simple Flask app exposing an upload route and returning the colorized image (if model available)."""
from flask import Flask, request, send_file, render_template_string
import os
import numpy as np
import cv2
import io
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.model import load_colorization_model
from backend.inference import colorize_image

app = Flask(__name__)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_DIR = os.path.join(BASE_DIR, 'backend')

HTML = """<!doctype html>
<title>AI Image Colorization - Flask</title>
<h1>Upload a grayscale image</h1>
<form method=post enctype=multipart/form-data>
  <input type=file name=file>
  <input type=submit value=Upload>
</form>
{% if image %}
  <h2>Result</h2>
  <img src="{{ image }}" alt="result">
{% endif %}
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    result_url = None
    if request.method == 'POST' and 'file' in request.files:
        file = request.files['file']
        in_bytes = file.read()
        nparr = np.frombuffer(in_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Save input
        out_dir = os.path.join(BASE_DIR, 'static', 'images')
        os.makedirs(out_dir, exist_ok=True)
        input_path = os.path.join(out_dir, 'input.jpg')
        cv2.imwrite(input_path, img)

        try:
            net = load_colorization_model(
                os.path.join(MODEL_DIR, 'colorization_deploy_v2.prototxt'),
                os.path.join(MODEL_DIR, 'colorization_release_v2.caffemodel'),
                os.path.join(MODEL_DIR, 'pts_in_hull.npy')
            )
            colorized = colorize_image(net, img)
            out_path = os.path.join(out_dir, 'colorized.jpg')
            cv2.imwrite(out_path, cv2.cvtColor(colorized, cv2.COLOR_RGB2BGR))
            result_url = '/static/images/colorized.jpg'
        except Exception as e:
            result_url = None
    return render_template_string(HTML, image=result_url)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8501)
