import torch
import cv2
import numpy as np
from pathlib import Path
import argparse
import json


#path initialization

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "inputs"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "depth"

INTRINSICS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "intrinsics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


#Device

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("PyTorch:", torch.__version__)
print(
    "CUDA available:",
    torch.cuda.is_available()
)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# Load Metric3D

print("\nLoading Metric3D...")

model = torch.hub.load(
    "yvanyin/metric3d",
    "metric3d_vit_small",
    pretrain=True,
    trust_repo=True
)

model.to(device)
model.eval()

print("Metric3D loaded successfully!")


# Load image argument

parser = argparse.ArgumentParser(
    description="Estimate metric depth using Metric3D."
)

parser.add_argument(
    "image_name",
    help="Name of the image inside the inputs folder"
)

args = parser.parse_args()

image_path = (
    INPUT_DIR
    / args.image_name
)


#load original image

image = cv2.imread(
    str(image_path)
)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {image_path}"
    )


original_height, original_width = (
    image.shape[:2]
)

print(
    "\nOriginal image size:"
)

print(
    f"Width: {original_width}"
)

print(
    f"Height: {original_height}"
)


# OpenCV loads images as BGR

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


#load camera intrinsics here as well, done as per the paper, doesnt make much sense to me 

intrinsics_path = (
    INTRINSICS_DIR
    / "camera_intrinsics.json"
)

if not intrinsics_path.exists():
    raise FileNotFoundError(
        f"Could not find camera intrinsics: "
        f"{intrinsics_path}"
    )


print(
    "\nLoading camera intrinsics..."
)


with open(
    intrinsics_path,
    "r"
) as file:

    intrinsics = json.load(
        file
    )


fx = float(
    intrinsics["fx"]
)

fy = float(
    intrinsics["fy"]
)

cx = float(
    intrinsics["cx"]
)

cy = float(
    intrinsics["cy"]
)


print("\nOriginal camera intrinsics:")

print("fx =", fx)
print("fy =", fy)
print("cx =", cx)
print("cy =", cy)


#Metric3D input size 

input_height = 616
input_width = 1064


#Resize while preserving ratio

scale = min(
    input_height / original_height,
    input_width / original_width
)


resized_width = int(
    original_width * scale
)

resized_height = int(
    original_height * scale
)


print(
    "\nResize scale:",
    scale
)

print(
    "Resized image size:"
)

print(
    f"Width: {resized_width}"
)

print(
    f"Height: {resized_height}"
)


image_resized = cv2.resize(
    image_rgb,
    (
        resized_width,
        resized_height
    ),
    interpolation=cv2.INTER_LINEAR
)


#Scale camera intrinsics

fx_scaled = fx * scale

fy_scaled = fy * scale

cx_scaled = cx * scale

cy_scaled = cy * scale


print(
    "\nScaled camera intrinsics:"
)

print("fx =", fx_scaled)
print("fy =", fy_scaled)
print("cx =", cx_scaled)
print("cy =", cy_scaled)


#pad image to metric3D

pad_height = (
    input_height
    - resized_height
)

pad_width = (
    input_width
    - resized_width
)


pad_top = pad_height // 2

pad_bottom = (
    pad_height
    - pad_top
)


pad_left = pad_width // 2

pad_right = (
    pad_width
    - pad_left
)


image_padded = cv2.copyMakeBorder(
    image_resized,
    pad_top,
    pad_bottom,
    pad_left,
    pad_right,
    borderType=cv2.BORDER_CONSTANT,
    value=(0, 0, 0)
)


print(
    "\nPadding:"
)

print(
    "Top:",
    pad_top
)

print(
    "Bottom:",
    pad_bottom
)

print(
    "Left:",
    pad_left
)

print(
    "Right:",
    pad_right
)


print(
    "\nFinal model input shape:",
    image_padded.shape
)


# Principal point also shifts because of padding

cx_scaled += pad_left

cy_scaled += pad_top


print(
    "\nFinal adjusted intrinsics:"
)

print("fx =", fx_scaled)
print("fy =", fy_scaled)
print("cx =", cx_scaled)
print("cy =", cy_scaled)


# --------------------------------------------------
# 10. NORMALIZE IMAGE
# --------------------------------------------------

mean = np.array(
    [
        123.675,
        116.28,
        103.53
    ],
    dtype=np.float32
)

std = np.array(
    [
        58.395,
        57.12,
        57.375
    ],
    dtype=np.float32
)


image_float = (
    image_padded
    .astype(np.float32)
)


image_normalized = (
    image_float
    - mean
) / std


#convert to pytorch tensor, later fed into depht_estimator

image_tensor = torch.from_numpy(
    image_normalized
)


# HWC -> CHW

image_tensor = image_tensor.permute(
    2,
    0,
    1
)


# Add batch dimension

image_tensor = image_tensor.unsqueeze(
    0
)


image_tensor = image_tensor.to(
    device
)


print(
    "\nFinal tensor shape:",
    image_tensor.shape
)


#Run the model

print(
    "\nRunning Metric3D..."
)


with torch.no_grad():

    prediction = model.inference(
        {
            "input": image_tensor
        }
    )


print(
    "Inference completed!"
)


#Extract Depth

depth = prediction[0]

depth = depth.squeeze()

depth = depth.cpu().numpy()


print(
    "\nRaw predicted depth shape:",
    depth.shape
)

print(
    "Minimum depth:",
    depth.min()
)

print(
    "Maximum depth:",
    depth.max()
)

print(
    "Mean depth:",
    depth.mean()
)


#Remove Padding from depth

depth_unpadded = depth[
    pad_top:pad_top + resized_height,
    pad_left:pad_left + resized_width
]


print(
    "\nDepth after removing padding:",
    depth_unpadded.shape
)


#Resize depth back to original size

depth_original = cv2.resize(
    depth_unpadded,
    (
        original_width,
        original_height
    ),
    interpolation=cv2.INTER_LINEAR
)


print(
    "Final depth shape:",
    depth_original.shape
)


#metric depth

CANONICAL_FOCAL_LENGTH = 1000.0


# Use focal length after resize but before padding.
# Padding does not change focal length.

canonical_to_real_scale = (
    fx_scaled
    / CANONICAL_FOCAL_LENGTH
)


print(
    "\nApplying canonical-to-metric conversion..."
)

print(
    "Focal length used:",
    fx_scaled
)

print(
    "Scale factor:",
    canonical_to_real_scale
)


depth_metric = (
    depth_original
    * canonical_to_real_scale
)


print(
    "\nFinal metric depth statistics:"
)

print(
    "Minimum depth:",
    depth_metric.min()
)

print(
    "Maximum depth:",
    depth_metric.max()
)

print(
    "Mean depth:",
    depth_metric.mean()
)


#Save final metric depth

depth_output_path = (
    OUTPUT_DIR
    / "depth.npy"
)


np.save(
    depth_output_path,
    depth_metric
)


print(
    "\nSaved final metric depth:"
)

print(
    depth_output_path
)


#Create depth visualization itself, (mostly for analysis)

depth_normalized = cv2.normalize(
    depth_metric,
    None,
    0,
    255,
    cv2.NORM_MINMAX
)


depth_normalized = (
    depth_normalized
    .astype(np.uint8)
)


visualization_output_path = (
    OUTPUT_DIR
    / "depth_visualization.png"
)


cv2.imwrite(
    str(visualization_output_path),
    depth_normalized
)


print(
    "\nSaved depth visualization:"
)

print(
    visualization_output_path
)


print(
    "\nDepth estimation completed!"
)

