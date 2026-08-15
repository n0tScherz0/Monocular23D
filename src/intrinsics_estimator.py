import argparse
import json
from pathlib import Path

import torch
from geocalib import GeoCalib
from PIL import Image


#initialize path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "inputs"
INTRINSICS_DIR = PROJECT_ROOT / "outputs" / "intrinsics"

INTRINSICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


#use gpu if available

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


#load geocalib

print("\nLoading GeoCalib...")

model = GeoCalib().to(device)

model.eval()

print("GeoCalib loaded successfully!")


#load image + take argument

parser = argparse.ArgumentParser(
    description="Estimate camera intrinsics using GeoCalib."
)

parser.add_argument(
    "image_name",
    help="Name of the image inside the inputs folder"
)

args = parser.parse_args()

image_path = INPUT_DIR / args.image_name


if not image_path.exists():
    raise FileNotFoundError(
        f"Could not find image: {image_path}"
    )


# ------------------------------------------------------------
# LOAD ORIGINAL IMAGE SIZE
# ------------------------------------------------------------

with Image.open(image_path) as original_image:
    width, height = original_image.size

print("\nOriginal image size:")
print("Width:", width)
print("Height:", height)


# ------------------------------------------------------------
# LOAD IMAGE FOR GEOCALIB
# ------------------------------------------------------------

print("\nLoading image...")

image = model.load_image(
    str(image_path)
).to(device)

print("Image loaded successfully!")
print("Image tensor shape:", image.shape)


# ------------------------------------------------------------
# RUN CAMERA CALIBRATION
# ------------------------------------------------------------

print("\nEstimating camera intrinsics...")

with torch.no_grad():
    result = model.calibrate(image)

camera = result["camera"]

print("Camera calibration completed!")


# ------------------------------------------------------------
# EXTRACT CAMERA INTRINSICS
# ------------------------------------------------------------

# GeoCalib returns the focal lengths as:
# [fx, fy]

focal_length = (
    camera.f
    .squeeze()
    .detach()
    .cpu()
    .numpy()
)

fx = float(focal_length[0])
fy = float(focal_length[1])


# GeoCalib returns the principal point as:
# [cx, cy]

principal_point = (
    camera.c
    .squeeze()
    .detach()
    .cpu()
    .numpy()
)

cx = float(principal_point[0])
cy = float(principal_point[1])


print("\nPredicted camera intrinsics:")
print("fx =", fx)
print("fy =", fy)
print("cx =", cx)
print("cy =", cy)


#saves camera intrinsics as json file, later used in pointcloud.py for pointcloud generation

output_path = (
    INTRINSICS_DIR /
    "camera_intrinsics.json"
)

camera_data = {
    "fx": fx,
    "fy": fy,
    "cx": cx,
    "cy": cy,
    "image_width": width,
    "image_height": height,
    "camera_model": "pinhole"
}

with open(output_path, "w") as file:
    json.dump(
        camera_data,
        file,
        indent=4
    )


print("\nCamera intrinsics saved to:")
print(output_path)



