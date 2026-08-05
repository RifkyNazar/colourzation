"""
====================================================
TATA VISION
Image Colorization Module
====================================================

Author : Team TATA VISION

Description:
This module performs automatic image colorization
using a pretrained Caffe Deep Neural Network.
"""

import os
import cv2
import numpy as np
import logging
# --------------------------------------------------
# Logger Configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s : %(message)s"
)

# --------------------------------------------------
# Project Directories
# --------------------------------------------------


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# --------------------------------------------------
# Model Files
# --------------------------------------------------

PROTOTXT_PATH = os.path.join(
    MODEL_DIR,
    "models_colorization_deploy_v2.prototxt"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "colorization_release_v2.caffemodel"
)

POINTS_PATH = os.path.join(
    MODEL_DIR,
    "pts_in_hull.npy"
)

# --------------------------------------------------
# Display Model Information
# --------------------------------------------------

def show_model_paths():

    print("========== TATA VISION ==========")
    print("Prototxt :", PROTOTXT_PATH)
    print("Model    :", MODEL_PATH)
    print("Points   :", POINTS_PATH)
# --------------------------------------------------
# Load Colorization Model
# --------------------------------------------------

def load_model():
    """
    Load the pretrained colorization model.
    """

    logging.info("Loading Colorization Model...")

    try:

        net = cv2.dnn.readNetFromCaffe(
            PROTOTXT_PATH,
            MODEL_PATH
        )

        pts = np.load(POINTS_PATH)

        class8 = net.getLayerId("class8_ab")
        conv8 = net.getLayerId("conv8_313_rh")

        pts = pts.transpose().reshape(2, 313, 1, 1)

        net.getLayer(class8).blobs = [
            pts.astype("float32")
        ]

        net.getLayer(conv8).blobs = [
            np.full((1, 313), 2.606, dtype="float32")
        ]

        logging.info("Model Loaded Successfully!")

        return net

    except Exception as e:

        logging.error(f"Failed to load model: {e}")

        raise
# --------------------------------------------------
# Read Input Image
# --------------------------------------------------

def read_image(image_path):
    """
    Read an input image from disk.
    """

    logging.info(f"Reading image: {image_path}")

    try:

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(
                "Unable to read the image."
            )

        logging.info("Image Loaded Successfully!")

        return image

    except Exception as e:

        logging.error(f"Image loading failed: {e}")

        raise
# --------------------------------------------------
# Preprocess Image
# --------------------------------------------------

def preprocess_image(image):

    # Convert image to float
    scaled = image.astype("float32") / 255.0

    # Convert RGB to LAB
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    # Resize to model input size
    resized = cv2.resize(lab, (224, 224))

    # Extract L channel
    L = cv2.split(resized)[0]

    # Mean centering
    L -= 50

    logging.info("Image Preprocessed Successfully!")

    return lab, L
# --------------------------------------------------
# Predict Color Channels
# --------------------------------------------------

def predict_colors(net, L, original_shape):

    # Convert L channel into DNN input
    net.setInput(cv2.dnn.blobFromImage(L))

    # Predict 'a' and 'b' color channels
    ab = net.forward()[0].transpose((1, 2, 0))

    # Resize prediction to original image size
    ab = cv2.resize(
        ab,
        (original_shape[1], original_shape[0])
    )

    logging.info("Color Prediction Completed!")

    return ab
# --------------------------------------------------
# Postprocess Image
# --------------------------------------------------

def postprocess_image(lab, ab):

    # Extract original L channel
    L = cv2.split(lab)[0]

    # Combine L with predicted a,b channels
    colorized = np.concatenate(
        (L[:, :, np.newaxis], ab),
        axis=2
    )

    # Convert LAB to BGR
    colorized = cv2.cvtColor(
        colorized,
        cv2.COLOR_LAB2BGR
    )

    # Clip pixel values
    colorized = np.clip(colorized, 0, 1)

    # Convert to uint8
    colorized = (255 * colorized).astype("uint8")

    logging.info("Image Postprocessing Completed!")

    return colorized
# --------------------------------------------------
# Save Output Image
# --------------------------------------------------

def save_image(image, filename):

    # Create output folder if it does not exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    cv2.imwrite(output_path, image)

    logging.info("Image Saved Successfully!")
    print(f"Output Path: {output_path}")

    return output_path
# --------------------------------------------------
# Complete Colorization Pipeline
# --------------------------------------------------

def colorize_image(image_path, output_name):

    # Load AI model
    net = load_model()

    # Read image
    image = read_image(image_path)

    # Preprocess
    lab, L = preprocess_image(image)

    # Predict colors
    ab = predict_colors(net, L, image.shape)

    # Reconstruct final image
    colorized = postprocess_image(lab, ab)

    # Save result
    output_path = save_image(colorized, output_name)

    return output_path
if __name__ == "__main__":

    show_model_paths()

    input_image = os.path.join(
        UPLOAD_DIR,
        "test.jpg"
    )

    output_image = "colorized_test.jpg"

    result = colorize_image(
        input_image,
        output_image
    )

    print("\n=================================")
    print("Colorization Completed Successfully!")
    print(result)