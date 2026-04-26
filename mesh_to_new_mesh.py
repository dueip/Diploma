import sys
import os
import meshio


def main():
    if len(sys.argv) != 3:
        print("Usage: python convert_msh.py <input.msh> <output.msh>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' not found.")
        sys.exit(1)

    print(f"Reading mesh: {input_file}")
    mesh = meshio.read(input_file)

    print(f"Writing cleaned mesh: {output_file}")

    # Force conversion to Gmsh v2 format (MuJoCo-friendly)
    meshio.write(
        output_file,
        mesh,
        file_format="gmsh22"
    )

    print("Done!")
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()