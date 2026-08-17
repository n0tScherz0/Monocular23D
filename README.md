


# Monocular 2D-to-3D Reconstruction Pipeline

An end-to-end computer vision pipeline that reconstructs a 3D model from a **single RGB image** using monocular metric depth estimation, camera calibration, geometric back-projection, point cloud generation, and surface reconstruction.

The pipeline combines pretrained computer vision models with classical 3D geometry to transform a 2D image into a colored 3D point cloud, reconstruct a surface mesh, and export the final result as a **GLB 3D model**.

## Reconstruction Results

<table>
<tr>
<td width="50%" align="center">
<img src="assets/input.jpg" alt="Original Input Image" width="100%">
<br>
<b>Original RGB Image</b>
</td>

<td width="50%" align="center">
<img src="assets/depth.png" alt="Estimated Depth Map" width="100%">
<br>
<b>Metric Depth Estimation</b>
</td>
</tr>

<tr>
<td width="50%" align="center">
<img src="assets/pointcloud.gif" alt="Generated Point Cloud" width="100%">
<br>
<b>Generated Colored Point Cloud</b>
</td>

<td width="50%" align="center">
<img src="assets/mesh.gif" alt="Reconstructed Mesh" width="100%">
<br>
<b>Reconstructed 3D Mesh</b>
</td>
</tr>
</table>

## Pipeline Overview

```text
Input RGB Image
        │
        ▼
┌───────────────────┐
│     GeoCalib      │
│ Camera Intrinsics │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│     Metric3D      │
│ Metric Depth Map  │
└─────────┬─────────┘
          │
          ▼
┌─────────────────────────┐
│ Geometric Back-Projection│
└────────────┬────────────┘
             │
             ▼
      Colored Point Cloud
             │
             ▼
┌─────────────────────────┐
│ Point Cloud Processing  │
│ • Downsampling          │
│ • Normal Estimation     │
│ • Normal Orientation    │
└────────────┬────────────┘
             │
             ▼
       Surface Reconstruction
             │
             ▼
       Final GLB Model
```

## Features

* Reconstructs a 3D representation from a single RGB image.
* Uses **Metric3D** for monocular metric depth estimation.
* Uses **GeoCalib** to estimate camera intrinsics automatically.
* Generates dense colored point clouds through geometric back-projection.
* Performs point cloud downsampling and normal estimation.
* Supports surface reconstruction using Ball Pivoting and Poisson-based meshing.
* Exports the reconstructed model as a GLB file.
* Provides a Python pipeline that automates the complete reconstruction workflow.

## Project Structure

```text
Monocular23D/
│
├── pipeline.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── inputs/
│   └── Place input images here
│
├── outputs/
│   ├── depth/
│   ├── intrinsics/
│   ├── pointcloud/
│   ├── mesh/
│   └── model/
│
└── src/
    ├── depth_estimator.py
    ├── intrinsics_estimator.py
    ├── pointcloud.py
    ├── mesh.py
    └── export_glb.py
```

## Installation

> **Note:** This project was developed and tested in a dedicated Python environment with CUDA support. Installation can require additional configuration depending on your operating system, Python version, PyTorch version, and CUDA setup.

### 1. Clone the Repository

```bash
git clone https://github.com/n0tScherz0/Monocular23D.git
cd Monocular23D
```

### 2. Create a Virtual Environment

```bash
python -m venv metric3d_env
```

Activate the environment.

**Windows PowerShell:**

```powershell
.\metric3d_env\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\metric3d_env\Scripts\Activate.ps1
```

### 3. Install PyTorch

Install a PyTorch version compatible with your CUDA environment.

The development environment used:

```text
PyTorch: 2.0.1
CUDA: 11.8
```

Example installation:

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU availability:

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

### 4. Install Project Dependencies

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The project uses dependencies including:

* PyTorch
* OpenCV
* NumPy
* Open3D
* MMCV
* MMEngine
* Metric3D
* GeoCalib
* Kornia
* TIMM
* Plyfile

### 5. Install GeoCalib

GeoCalib is installed directly from its GitHub repository:

```bash
pip install git+https://github.com/cvg/GeoCalib.git
```

### 6. Verify the Environment

Run:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

## Usage

### 1. Add an Image

Place an input image inside:

```text
inputs/
```

For example:

```text
inputs/
└── burger.jpg
```

### 2. Run the Pipeline

From the project root:

```bash
python pipeline.py burger.jpg
```

The pipeline executes the following stages:

1. Camera intrinsic estimation using GeoCalib.
2. Metric depth estimation using Metric3D.
3. Geometric back-projection to generate a colored point cloud.
4. Point cloud processing and normal estimation.
5. Surface mesh reconstruction.
6. GLB export.

## Output

The generated files are stored inside the `outputs/` directory:

```text
outputs/
│
├── depth/
│   ├── depth.npy
│   └── depth_visualization.png
│
├── intrinsics/
│   └── camera_intrinsics.json
│
├── pointcloud/
│   └── pointcloud.ply
│
├── mesh/
│   └── mesh.ply
│
└── model/
    └── final_model.glb
```

The final 3D model can be found at:

```text
outputs/model/final_model.glb
```

## How the Reconstruction Works

### 1. Camera Intrinsic Estimation

A single RGB image does not contain explicit camera calibration information.

**GeoCalib** is used to estimate intrinsic camera parameters such as:

* Focal length (`fx`, `fy`)
* Principal point (`cx`, `cy`)

These parameters are used to construct the camera model required for geometric back-projection.

### 2. Metric Depth Estimation

**Metric3D** predicts a dense depth map from the input RGB image.

Each pixel receives an estimated depth value:

```text
Z = Depth(u, v)
```

This produces a dense representation of the visible scene geometry.

### 3. Geometric Back-Projection

Using the camera intrinsics and predicted depth, each pixel is projected into 3D space:

```text
X = (u - cx) × Z / fx

Y = (v - cy) × Z / fy

Z = Depth(u, v)
```

The RGB value associated with each pixel is preserved, producing a colored 3D point cloud.

### 4. Point Cloud Processing

The generated point cloud is processed using Open3D.

This includes:

* Voxel downsampling
* Normal estimation
* Normal orientation
* Removal of invalid points

### 5. Surface Reconstruction

The processed point cloud is converted into a surface mesh using reconstruction techniques including:

* Ball Pivoting
* Poisson Surface Reconstruction

The mesh is cleaned by removing small disconnected components and unreferenced vertices.

### 6. GLB Export

The reconstructed mesh is exported as a GLB file for visualization in standard 3D viewers and applications.

## Known Limitations

This project reconstructs **visible scene geometry from a single image**. A single RGB image does not contain complete information about occluded surfaces or the back side of objects.

Current limitations include:

* Reconstruction quality depends heavily on the predicted depth map.
* Objects with weak depth separation from the background can partially merge with surrounding surfaces.
* Occluded geometry cannot be recovered from a single viewpoint.
* The pipeline reconstructs visible surfaces rather than generating a complete 360° object.
* Point cloud and mesh quality depend on depth consistency, camera parameter estimation, normal estimation, and meshing parameters.
* Complex scenes can produce disconnected or distorted geometry.

## Future Improvements

Potential improvements include:

* Semantic object segmentation before reconstruction.
* Object-aware depth refinement.
* Improved point cloud filtering and outlier removal.
* Adaptive meshing based on local point density.
* Depth edge preservation and discontinuity refinement.
* Multi-view reconstruction support.
* Gaussian Splatting or neural surface representations.
* Interactive web-based visualization and deployment.

## Technologies Used

* Python
* PyTorch
* OpenCV
* NumPy
* Open3D
* Metric3D
* GeoCalib
* MMCV
* MMEngine
* TIMM

## Acknowledgements

This project builds upon the following research and open-source projects:

* Metric3D for monocular metric depth estimation.
* GeoCalib for camera calibration from a single image.
* Open3D for point cloud and mesh processing.

---

## Author

**Aniket Dhande**

AI/ML and Computer Vision enthusiast building end-to-end machine learning and 3D computer vision systems.
