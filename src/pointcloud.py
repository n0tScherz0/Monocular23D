import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from pathlib import Path
import argparse
import json


#path initialization

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "inputs"

DEPTH_DIR = PROJECT_ROOT / "outputs" / "depth"

POINTCLOUD_DIR = PROJECT_ROOT / "outputs" / "pointcloud"

INTRINSICS_DIR = PROJECT_ROOT / "outputs" / "intrinsics"

POINTCLOUD_DIR.mkdir(
    parents=True,
    exist_ok=True
)


#load image

parser = argparse.ArgumentParser(
    description="Generate a point cloud from an image and its depth map."
)

parser.add_argument(
    "image_name",
    help="Name of the original image inside the inputs folder"
)

args = parser.parse_args()

image_path = INPUT_DIR / args.image_name

image = cv2.imread(str(image_path))  #using str for input for .imread()

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {image_path}"
    )


# OpenCV loads images as BGR
image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

height, width = image.shape[:2]

print("Image shape:", image.shape)


#load depth map

depth_path = DEPTH_DIR / "depth.npy"

if not depth_path.exists():
    raise FileNotFoundError(
        f"Could not find scaled depth map: {depth_path}"
    )

print("\nLoading scaled Metric3D depth...")

depth = np.load(depth_path)

print("Depth file:", depth_path)
print("Depth shape:", depth.shape)

print(
    "Depth range:",
    depth.min(),
    "to",
    depth.max()
)


# check if depth map matches image (safety check)

if depth.shape != (height, width):
    raise ValueError(
        f"Image and depth dimensions don't match.\n"
        f"Image: {height}x{width}\n"
        f"Depth: {depth.shape}"
    )


# load predicted camera intrinsics from geocalib

intrinsics_path = (
    INTRINSICS_DIR
    / "camera_intrinsics.json"
)

if not intrinsics_path.exists():
    raise FileNotFoundError(
        f"Could not find camera intrinsics: {intrinsics_path}"
    )


with open(intrinsics_path, "r") as file:
    intrinsics = json.load(file)


fx = float(intrinsics["fx"])
fy = float(intrinsics["fy"])

cx = float(intrinsics["cx"])
cy = float(intrinsics["cy"])


print("\nPredicted camera intrinsics:")

print("fx =", fx)
print("fy =", fy)
print("cx =", cx)
print("cy =", cy)


#create pizel coordinate grid

u, v = np.meshgrid(
    np.arange(width),
    np.arange(height)
)


#magic

Z = depth

X = (u - cx) * Z / fx

Y = (v - cy) * Z / fy


#flatten for input into mehs reconstruction

X = X.reshape(-1)

Y = Y.reshape(-1)

Z = Z.reshape(-1)

colors = image.reshape(
    -1,
    3
)


#remove invalid values (leaves gaps for non finite values?)

valid = (
    np.isfinite(Z)
    &
    (Z > 0)
)


X = X[valid]

Y = Y[valid]

Z = Z[valid]

colors = colors[valid]


print("\nValid points:", len(X))


#create ply vertex array

vertices = np.empty(
    len(X),
    dtype=[
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
)


vertices["x"] = X

vertices["y"] = Y

vertices["z"] = Z


vertices["red"] = colors[:, 0]

vertices["green"] = colors[:, 1]

vertices["blue"] = colors[:, 2]


#save point cloud to output path

output_path = (
    POINTCLOUD_DIR
    / "pointcloud.ply"
)


vertex_element = PlyElement.describe(
    vertices,
    "vertex"
)


PlyData(
    [vertex_element]
).write(
    str(output_path)
)


print("\nPoint cloud saved to:")
print(output_path)