import open3d as o3d
from pathlib import Path

#path initialization

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MESH_DIR = PROJECT_ROOT / "outputs" / "mesh"
MODEL_DIR = PROJECT_ROOT / "outputs" / "model"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

#load mesh

input_path = MESH_DIR / "mesh.ply"
output_path = MODEL_DIR / "final_model.glb"

if not input_path.exists():
    raise FileNotFoundError(
        f"Could not find mesh: {input_path}"
    )

print("Loading mesh...")

mesh = o3d.io.read_triangle_mesh(input_path)

if mesh.is_empty():
    raise RuntimeError("Could not load mesh.")

print("Vertices:", len(mesh.vertices))
print("Triangles:", len(mesh.triangles))


# safety check to see if normals exist

if not mesh.has_vertex_normals():
    print("Computing vertex normals...")
    mesh.compute_vertex_normals()
else:
    print("Vertex normals already exist.")


# edgge case for vertex colors

if mesh.has_vertex_colors():
    print("Vertex colors found.")
else:
    print("WARNING: No vertex colors found.")
    print("The GLB will contain geometry but may appear untextured.")


#export to glb

print("\nExporting to GLB...")

success = o3d.io.write_triangle_mesh(
    str(output_path),
    mesh,
    write_vertex_normals=True,
    write_vertex_colors=True
)

if not success:
    raise RuntimeError("Failed to export GLB.")

print("\nGLB exported successfully!")
print("Saved to:", output_path)