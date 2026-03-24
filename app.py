import os
import io
import numpy as np
from flask import Flask, request, send_file, render_template, jsonify
from PIL import Image
from stl import mesh

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

MAX_SIZE = 256  # cap resolution to keep mesh size reasonable


def image_to_stl(img: Image.Image, height_scale: float = 20.0) -> bytes:
    """Convert a PIL image to an STL heightmap mesh."""
    img = img.convert("L")  # grayscale

    # Resize so the mesh stays manageable
    w, h = img.size
    if w > MAX_SIZE or h > MAX_SIZE:
        ratio = min(MAX_SIZE / w, MAX_SIZE / h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    grid = np.array(img, dtype=np.float32) / 255.0 * height_scale  # (H, W)
    H, W = grid.shape

    # Build vertices: top surface + flat bottom at z=0
    # For each cell (i,j) we create 2 triangles on the top surface
    # Plus a solid base so the STL is printable

    num_top_faces = (H - 1) * (W - 1) * 2
    num_side_faces = 2 * (H - 1) * 2 + 2 * (W - 1) * 2  # 4 sides
    num_bottom_faces = (H - 1) * (W - 1) * 2
    total_faces = num_top_faces + num_side_faces + num_bottom_faces

    faces = np.zeros(total_faces, dtype=mesh.Mesh.dtype)
    idx = 0

    # Top surface
    for i in range(H - 1):
        for j in range(W - 1):
            # Two triangles per quad
            v0 = [j,     i,     grid[i,     j    ]]
            v1 = [j + 1, i,     grid[i,     j + 1]]
            v2 = [j,     i + 1, grid[i + 1, j    ]]
            v3 = [j + 1, i + 1, grid[i + 1, j + 1]]

            faces["vectors"][idx] = [v0, v1, v2]
            idx += 1
            faces["vectors"][idx] = [v1, v3, v2]
            idx += 1

    # Bottom face (flat at z=0)
    for i in range(H - 1):
        for j in range(W - 1):
            v0 = [j,     i,     0]
            v1 = [j + 1, i,     0]
            v2 = [j,     i + 1, 0]
            v3 = [j + 1, i + 1, 0]

            faces["vectors"][idx] = [v0, v2, v1]
            idx += 1
            faces["vectors"][idx] = [v1, v2, v3]
            idx += 1

    # Side walls
    # Front (i=0)
    for j in range(W - 1):
        v0 = [j,     0, 0             ]
        v1 = [j + 1, 0, 0             ]
        v2 = [j,     0, grid[0, j    ]]
        v3 = [j + 1, 0, grid[0, j + 1]]
        faces["vectors"][idx] = [v0, v2, v1]; idx += 1
        faces["vectors"][idx] = [v1, v2, v3]; idx += 1

    # Back (i=H-1)
    for j in range(W - 1):
        v0 = [j,     H - 1, 0                 ]
        v1 = [j + 1, H - 1, 0                 ]
        v2 = [j,     H - 1, grid[H - 1, j    ]]
        v3 = [j + 1, H - 1, grid[H - 1, j + 1]]
        faces["vectors"][idx] = [v0, v1, v2]; idx += 1
        faces["vectors"][idx] = [v1, v3, v2]; idx += 1

    # Left (j=0)
    for i in range(H - 1):
        v0 = [0, i,     0             ]
        v1 = [0, i + 1, 0             ]
        v2 = [0, i,     grid[i,     0]]
        v3 = [0, i + 1, grid[i + 1, 0]]
        faces["vectors"][idx] = [v0, v1, v2]; idx += 1
        faces["vectors"][idx] = [v1, v3, v2]; idx += 1

    # Right (j=W-1)
    for i in range(H - 1):
        v0 = [W - 1, i,     0                 ]
        v1 = [W - 1, i + 1, 0                 ]
        v2 = [W - 1, i,     grid[i,     W - 1]]
        v3 = [W - 1, i + 1, grid[i + 1, W - 1]]
        faces["vectors"][idx] = [v0, v2, v1]; idx += 1
        faces["vectors"][idx] = [v1, v2, v3]; idx += 1

    solid = mesh.Mesh(faces)

    buf = io.BytesIO()
    solid.save("temp.stl")  # numpy-stl needs a file path
    with open("temp.stl", "rb") as f:
        buf.write(f.read())
    os.remove("temp.stl")
    buf.seek(0)
    return buf


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/convert", methods=["POST"])
def convert():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    scale = float(request.form.get("scale", 20.0))
    scale = max(1.0, min(scale, 100.0))  # clamp between 1–100

    try:
        img = Image.open(file.stream)
        stl_buf = image_to_stl(img, height_scale=scale)
        stem = os.path.splitext(file.filename)[0]
        return send_file(
            stl_buf,
            mimetype="application/octet-stream",
            as_attachment=True,
            download_name=f"{stem}_heightmap.stl",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
