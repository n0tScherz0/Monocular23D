import subprocess
import sys
from pathlib import Path


# initialize the path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"


#helper function to run the tasks in the pipeline

def run_script(script_name, *args):
    """
    Run a Python script from the src directory.
    """

    script_path = SRC_DIR / script_name

    if not script_path.exists():
        raise FileNotFoundError(
            f"Could not find script: {script_path}"
        )

    command = [
        sys.executable,
        str(script_path),
        *args
    ]

    print("\n" + "=" * 60)
    print(f"Running: {script_name}")
    print("=" * 60)

    subprocess.run(
        command,
        check=True
    )


# main pipeline : Detph estimation -> camera intrinsics estimation -> point cloud generation -> mesh reconstruction -> export as glb

def run_pipeline(image_name):

    print("\nStarting 2D to 3D reconstruction pipeline...")
    print(f"Input image: {image_name}")


    #Depth Estimation

    run_script(
        "depth_estimator.py",
        image_name
    )


    #Camera Intrinsics Estimation

    run_script(
        "intrinsics_estimator.py",
        image_name
    )


    #point Cloud generation 

    run_script(
        "pointcloud.py",
        image_name
    )


    #Mesh reconstruction

    run_script(
        "mesh.py"
    )


    #GLB Export

    run_script(
        "export_glb.py"
    )


    #pipeline complete

    final_model_path = (
        PROJECT_ROOT
        / "outputs"
        / "model"
        / "final_model.glb"
    )

    if not final_model_path.exists():
        raise RuntimeError(
            "Pipeline completed, but final_model.glb was not created."
        )

    print("\n" + "=" * 60)
    print("2D TO 3D PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("\nFinal model:")
    print(final_model_path)


# ============================================================
# COMMAND LINE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage: python pipeline.py <image_name>"
        )

        sys.exit(1)

    image_name = sys.argv[1]

    run_pipeline(image_name)



