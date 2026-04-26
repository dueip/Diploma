import sys
import os
import meshio
import numpy as np


def main():
    if len(sys.argv) != 3:
        print("Usage: python convert_msh.py <input.msh> <output_base>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_base = sys.argv[2]

    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' not found.")
        sys.exit(1)

    print(f"Reading mesh: {input_file}")
    mesh = meshio.read(input_file)

    # Extract vertices
    points = mesh.points
    print(f"Loaded {len(points)} vertices")

    # Extract tetrahedra
    tets = None
    for cell_block in mesh.cells:
        if cell_block.type == "tetra":
            tets = cell_block.data
            break

    if tets is None:
        print("Error: No tetrahedra found in mesh.")
        sys.exit(1)

    print(f"Loaded {len(tets)} tetrahedra")

    # Output files
    vertices_file = f"{output_base}_vertices.txt"
    tets_file = f"{output_base}_tets.txt"

    np.savetxt(vertices_file, points, fmt="%.6f")
    np.savetxt(tets_file, tets, fmt="%d")

    print("Done!")
    print(f"Vertices saved to: {vertices_file}")
    print(f"Tetrahedra saved to: {tets_file}")


if __name__ == "__main__":
    main()