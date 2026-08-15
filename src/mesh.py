import numpy as np
import open3d as o3d
from pathlib import Path


# path initialization 

PROJECT_ROOT = Path(__file__).resolve().parent.parent

POINTCLOUD_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "pointcloud"
)

MESH_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "mesh"
)

MESH_DIR.mkdir(
    parents=True,
    exist_ok=True
)


#load point cloud 
pointcloud_path = (
    POINTCLOUD_DIR
    / "pointcloud.ply"
)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("POINTCLOUD_DIR:", POINTCLOUD_DIR)
print("Looking for:", pointcloud_path)


if not pointcloud_path.exists():

    raise FileNotFoundError(
        f"Could not find point cloud: "
        f"{pointcloud_path}"
    )


print("\nLoading point cloud...")

pcd = o3d.io.read_point_cloud(
    str(pointcloud_path)
)


if pcd.is_empty():

    raise RuntimeError(
        "Could not load point cloud."
    )


print(
    "Original points:",
    len(pcd.points)
)


#removing non finite points

print(
    "\nRemoving invalid points..."
)

pcd.remove_non_finite_points()

print(
    "Points after invalid-point removal:",
    len(pcd.points)
)


#point cloud scale compute

print(
    "\nAnalyzing point cloud scale..."
)


points = np.asarray(
    pcd.points
)


min_bound = points.min(
    axis=0
)

max_bound = points.max(
    axis=0
)


extent = (
    max_bound
    - min_bound
)


max_extent = float(
    np.max(extent)
)


print(
    "Point cloud extent:",
    extent
)

print(
    "Maximum extent:",
    max_extent
)


# Adaptive down sampling

# Instead of using a fixed voxel size such as 0.01,
# scale it relative to the actual size of the point cloud.

voxel_size = max(
    max_extent / 400.0,
    0.001
)


print(
    "\nVoxel size:",
    voxel_size
)


print(
    "Downsampling point cloud..."
)


pcd = pcd.voxel_down_sample(
    voxel_size=voxel_size
)


print(
    "Points after downsampling:",
    len(pcd.points)
)


# ============================================================
# 5. STATISTICAL OUTLIER REMOVAL
# ============================================================

print(
    "\nRemoving statistical outliers..."
)


pcd, inlier_indices = (
    pcd.remove_statistical_outlier(
        nb_neighbors=20,
        std_ratio=2.0
    )
)


print(
    "Points after outlier removal:",
    len(pcd.points)
)


# ============================================================
# 6. ESTIMATE NORMALS
# ============================================================

print(
    "\nEstimating normals..."
)


normal_radius = (
    voxel_size
    * 4
)


pcd.estimate_normals(
    search_param=(
        o3d.geometry
        .KDTreeSearchParamHybrid(
            radius=normal_radius,
            max_nn=30
        )
    )
)


print(
    "Normals estimated."
)


# ============================================================
# 7. ORIENT NORMALS TOWARDS CAMERA
# ============================================================

print(
    "\nOrienting normals towards camera..."
)


# Our point cloud was generated using:
#
# X = (u - cx) * Z / fx
# Y = (v - cy) * Z / fy
# Z = depth
#
# Therefore the virtual camera is located at
# the origin of the coordinate system.

camera_location = np.array(
    [
        0.0,
        0.0,
        0.0
    ]
)


pcd.orient_normals_towards_camera_location(
    camera_location=camera_location
)


print(
    "Normals oriented towards camera."
)


# ============================================================
# 8. POISSON SURFACE RECONSTRUCTION
# ============================================================

print(
    "\nRunning Poisson surface reconstruction..."
)


# Depth controls reconstruction resolution.
#
# 9 gives a reasonably detailed result while avoiding
# the extreme computation of higher values.

POISSON_DEPTH = 9


mesh, densities = (
    o3d.geometry
    .TriangleMesh
    .create_from_point_cloud_poisson(
        pcd,
        depth=POISSON_DEPTH,
        width=0,
        scale=1.1,
        linear_fit=False
    )
)


print(
    "Poisson reconstruction completed."
)

print(
    "Mesh vertices:",
    len(mesh.vertices)
)

print(
    "Mesh triangles:",
    len(mesh.triangles)
)


# ============================================================
# 9. REMOVE LOW-DENSITY POISSON GEOMETRY
# ============================================================

print(
    "\nRemoving low-density geometry..."
)


densities = np.asarray(
    densities
)


# Remove the lowest-density vertices.
#
# Poisson often creates floating or stretched
# geometry around poorly supported areas.

density_threshold = np.quantile(
    densities,
    0.02
)


vertices_to_remove = (
    densities
    < density_threshold
)


mesh.remove_vertices_by_mask(
    vertices_to_remove
)


print(
    "Low-density geometry removed."
)


print(
    "Vertices after density filtering:",
    len(mesh.vertices)
)

print(
    "Triangles after density filtering:",
    len(mesh.triangles)
)


# ============================================================
# 10. REMOVE SMALL DISCONNECTED COMPONENTS
# ============================================================

print(
    "\nRemoving small disconnected components..."
)


triangle_clusters, cluster_n_triangles, cluster_area = (
    mesh.cluster_connected_triangles()
)


triangle_clusters = np.asarray(
    triangle_clusters
)


cluster_n_triangles = np.asarray(
    cluster_n_triangles
)


if len(cluster_n_triangles) > 0:

    largest_cluster = np.max(
        cluster_n_triangles
    )


    # Keep components that contain at least
    # 0.5% of the triangles in the largest component.

    threshold = max(
        100,
        int(
            largest_cluster
            * 0.005
        )
    )


    triangles_to_remove = (
        cluster_n_triangles[
            triangle_clusters
        ]
        < threshold
    )


    mesh.remove_triangles_by_mask(
        triangles_to_remove
    )


    mesh.remove_unreferenced_vertices()


print(
    "Disconnected geometry cleaned."
)


print(
    "Cleaned vertices:",
    len(mesh.vertices)
)

print(
    "Cleaned triangles:",
    len(mesh.triangles)
)


# ============================================================
# 11. MESH CLEANUP
# ============================================================

print(
    "\nPerforming mesh cleanup..."
)


mesh.remove_duplicated_vertices()

mesh.remove_duplicated_triangles()

mesh.remove_degenerate_triangles()

mesh.remove_non_manifold_edges()

mesh.remove_unreferenced_vertices()


print(
    "Mesh cleanup completed."
)


# ============================================================
# 12. COMPUTE NORMALS
# ============================================================

print(
    "\nComputing mesh normals..."
)


mesh.compute_vertex_normals()


print(
    "Mesh normals computed."
)


# ============================================================
# 13. SAVE MESH
# ============================================================

output_path = (
    MESH_DIR
    / "mesh.ply"
)


print(
    "\nSaving mesh..."
)


success = (
    o3d.io.write_triangle_mesh(
        str(output_path),
        mesh,
        write_ascii=False,
        compressed=False
    )
)


if not success:

    raise RuntimeError(
        "Failed to save mesh."
    )


print(
    "Mesh saved to:"
)

print(
    output_path
)


# ============================================================
# 14. DISPLAY MESH
# ============================================================

print(
    "\nOpening mesh viewer..."
)


o3d.visualization.draw_geometries(
    [mesh],
    window_name=(
        "Metric3D Poisson Mesh"
    ),
    mesh_show_back_face=True
)


print(
    "\nDone."
)

