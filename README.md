# Monocular 2D-to-3D Reconstruction Pipeline

An end-to-end computer vision pipeline that reconstructs a 3D representation from a **single RGB image** using monocular metric depth estimation, camera calibration, geometric back-projection, colored point cloud generation, and surface reconstruction.

The pipeline combines pretrained computer vision models with classical 3D geometry to transform a 2D image into a dense colored point cloud, reconstruct a surface mesh, and export the final result as a **GLB 3D model**.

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
┌──────────────────────────┐
│ Geometric Back-Projection │
└────────────┬─────────────┘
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
* Performs point cloud downsampling, normal estimation, and normal orientation.
* Supports surface reconstruction using Ball Pivoting and Poisson-based meshing.
* Exports the reconstructed model as a GLB file.
* Provides an automated Python pipeline for end-to-end reconstruction.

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
├── assets/
│   ├── input.jpg
│   ├── depth.png
│   ├── pointcloud.gif
│   └── mesh.gif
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

> **Important:** This project was developed and tested in a dedicated Python environment with CUDA support. Compatibility between Python, PyTorch, CUDA, MMCV, and the system build environment is important.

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

The development environment used:

```text
Python: 3.10.11
PyTorch: 2.0.1
Torchvision: 0.15.2
CUDA Runtime: 11.8
```

Install the corresponding PyTorch build:

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU availability:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### 4. Install OpenMIM

Metric3D uses components from the OpenMMLab ecosystem. Install OpenMIM:

```bash
pip install openmim
```

### 5. Install MMEngine and MMCV

Install MMEngine:

```bash
mim install mmengine
```

Then install MMCV:

```bash
mim install mmcv==2.2.0
```

Verify the installation:

```bash
python -c "import mmcv; import mmengine; print('MMCV and MMEngine installed successfully')"
```

> **Note:** Depending on your Python, PyTorch, CUDA, and operating system configuration, MMCV may attempt to compile CUDA/C++ extensions locally.

### 6. CUDA and C++ Build Requirements

If MMCV fails to install or attempts to build extensions locally, you may need:

* NVIDIA CUDA Toolkit
* Visual Studio Community or Visual Studio Build Tools
* Desktop Development with C++
* MSVC C++ compiler
* Windows SDK
* CMake tools for Windows

After installing the CUDA Toolkit, verify that the CUDA compiler is available:

```bash
nvcc --version
```

> **Note:** A compatible prebuilt MMCV package may install without requiring CUDA Toolkit or Visual Studio. These tools are primarily required when local compilation is necessary.

### 7. Install GeoCalib

Install GeoCalib directly from its GitHub repository:

```bash
pip install git+https://github.com/cvg/GeoCalib.git
```

### 8. Install Remaining Dependencies

After PyTorch, MMEngine, MMCV, and GeoCalib are configured:

```bash
pip install -r requirements.txt
```

The project uses libraries including:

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

### 9. Verify the Environment

Run:

```python
import torch
import mmcv
import mmengine
import open3d as o3d
import cv2

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MMCV:", mmcv.__version__)
print("MMEngine:", mmengine.__version__)
print("Open3D:", o3d.__version__)
print("OpenCV:", cv2.__version__)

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
4. Point cloud downsampling and normal estimation.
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

The final reconstructed model can be found at:

```text
outputs/model/final_model.glb
```

## How the Reconstruction Works

### 1. Camera Intrinsic Estimation

A single RGB image does not explicitly contain camera calibration parameters.

**GeoCalib** estimates camera intrinsics required for geometric reconstruction, including:

* Focal lengths (`fx`, `fy`)
* Principal point (`cx`, `cy`)

These parameters define the camera model used during back-projection.

### 2. Metric Depth Estimation

**Metric3D** predicts a dense depth map from the input RGB image.

Each pixel receives an estimated depth value:

```text
Z = Depth(u, v)
```

The resulting depth map provides an estimate of the visible scene geometry.

### 3. Geometric Back-Projection

Using the predicted depth map and camera intrinsics, each pixel is projected into 3D space:

```text
X = (u - cx) × Z / fx

Y = (v - cy) × Z / fy

Z = Depth(u, v)
```

The RGB value corresponding to each pixel is preserved, producing a colored 3D point cloud.

### 4. Point Cloud Processing

The generated point cloud is processed using Open3D.

Processing includes:

* Voxel downsampling
* Normal estimation
* Normal orientation
* Removal of invalid depth points

### 5. Surface Reconstruction

The processed point cloud is converted into a surface mesh.

The pipeline experiments with reconstruction approaches including:

* Ball Pivoting
* Poisson Surface Reconstruction

Mesh post-processing includes removing small disconnected components and unreferenced vertices.

### 6. GLB Export

The reconstructed mesh is exported as a GLB file for visualization in standard 3D viewers and compatible applications.

## Known Limitations

This project reconstructs **visible scene geometry from a single RGB image**. A single viewpoint does not contain complete information about occluded surfaces or the back side of objects.

Current limitations include:

* Reconstruction quality depends heavily on monocular depth prediction.
* Objects with weak depth separation from the background can partially merge with surrounding geometry.
* Depth discontinuities between objects and their background may not always be sharply preserved.
* Occluded geometry cannot be recovered from a single viewpoint.
* The pipeline reconstructs visible surfaces rather than generating a complete 360° object.
* Point cloud and mesh quality depend on depth consistency, camera intrinsic estimation, normal estimation, and meshing parameters.
* Complex scenes can produce disconnected, noisy, or distorted geometry.

## Future Improvements

Potential improvements include:

* Semantic object segmentation before reconstruction.
* Object-aware depth refinement.
* Depth edge preservation and discontinuity refinement.
* Improved point cloud filtering and statistical outlier removal.
* Adaptive meshing based on local point density.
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
* OpenMIM
* TIMM
* Kornia
* Plyfile

## Acknowledgements

This project builds upon the following research and open-source projects:

* Metric3D for monocular metric depth estimation.
* GeoCalib for camera calibration from a single image.
* Open3D for point cloud and mesh processing.

---

## Author

**Aniket Dhande**

AI/ML and Computer Vision enthusiast building end-to-end machine learning and 3D computer vision systems.

