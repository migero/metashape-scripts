import Metashape
import math
import tempfile
import os
from PySide2 import QtWidgets, QtCore

class SkyGeneratorDialog(QtWidgets.QDialog):
    def __init__(self, default_x, default_y, default_z):
        super().__init__()
        self.setWindowTitle("Generate Icosphere Point Cloud")
        self.setModal(True)
        
        layout = QtWidgets.QVBoxLayout()
        
        # Center inputs
        center_group = QtWidgets.QGroupBox("Center")
        center_layout = QtWidgets.QFormLayout()
        
        self.x_edit = QtWidgets.QLineEdit(str(default_x))
        self.y_edit = QtWidgets.QLineEdit(str(default_y))
        self.z_edit = QtWidgets.QLineEdit(str(default_z))
        
        center_layout.addRow("X:", self.x_edit)
        center_layout.addRow("Y:", self.y_edit)
        center_layout.addRow("Z:", self.z_edit)
        
        center_group.setLayout(center_layout)
        layout.addWidget(center_group)
        
        # Parameters
        param_group = QtWidgets.QGroupBox("Parameters")
        param_layout = QtWidgets.QFormLayout()
        
        self.radius_edit = QtWidgets.QLineEdit("1.0")
        self.subdivision_spin = QtWidgets.QSpinBox()
        self.subdivision_spin.setRange(0, 10)
        self.subdivision_spin.setValue(1)
        self.top_half_check = QtWidgets.QCheckBox("Top Half Only")
        
        param_layout.addRow("Radius:", self.radius_edit)
        param_layout.addRow("Subdivision Level:", self.subdivision_spin)
        param_layout.addRow(self.top_half_check)
        
        param_group.setLayout(param_layout)
        layout.addWidget(param_group)
        
        # Buttons
        button_layout = QtWidgets.QHBoxLayout()
        self.ok_button = QtWidgets.QPushButton("OK")
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        
        button_layout.addStretch()
        button_layout.addWidget(self.cancel_button)
        button_layout.addWidget(self.ok_button)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)

def generate_icosphere(radius, subdivisions, top_half=False):
    # Icosahedron vertices
    t = (1 + math.sqrt(5)) / 2
    initial_verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)
    ]
    verts = []
    for v in initial_verts:
        norm = math.sqrt(sum(x**2 for x in v))
        verts.append((v[0]/norm, v[1]/norm, v[2]/norm))
    
    # Faces
    faces = [
        [0,11,5], [0,5,1], [0,1,7], [0,7,10], [0,10,11],
        [1,5,9], [5,11,4], [11,10,2], [10,7,6], [7,1,8],
        [3,9,4], [3,4,2], [3,2,6], [3,6,8], [3,8,9],
        [4,9,5], [2,4,11], [6,2,10], [8,6,7], [9,8,1]
    ]
    
    # Subdivide
    for _ in range(subdivisions):
        new_faces = []
        midpoints = {}
        def get_mid(i1, i2):
            key = tuple(sorted([i1, i2]))
            if key not in midpoints:
                v1 = verts[i1]
                v2 = verts[i2]
                m = ((v1[0]+v2[0])/2, (v1[1]+v2[1])/2, (v1[2]+v2[2])/2)
                norm = math.sqrt(sum(x**2 for x in m))
                if norm > 1e-10:
                    m = (m[0]/norm, m[1]/norm, m[2]/norm)
                else:
                    m = (0, 0, 1)  # fallback, shouldn't happen
                verts.append(m)
                midpoints[key] = len(verts) - 1
            return midpoints[key]
        
        for face in faces:
            a, b, c = face
            ab = get_mid(a, b)
            bc = get_mid(b, c)
            ca = get_mid(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = new_faces
    
    # Generate points
    points = []
    for v in verts:
        if top_half and v[1] < 0:
            continue
        points.append((v[0] * radius, v[1] * radius, v[2] * radius))
    return points

doc = Metashape.app.document
chunk = doc.chunk

if not chunk.transform:
    raise RuntimeError("Chunk has no transform")

# Compute current center (average camera center in world coordinates)
centers_world = []
for cam in chunk.cameras:
    if cam.transform:
        centers_world.append(cam.center)

if not centers_world:
    raise RuntimeError("No camera centers found")

current_center = Metashape.Vector([0, 0, 0])
for c in centers_world:
    current_center += c
current_center /= len(centers_world)

default_x = current_center.x
default_y = current_center.y
default_z = current_center.z

# Show dialog
app = QtWidgets.QApplication.instance()
if app is None:
    app = QtWidgets.QApplication([])

dialog = SkyGeneratorDialog(default_x, default_y, default_z)
if dialog.exec_():
    x = float(dialog.x_edit.text())
    y = float(dialog.y_edit.text())
    z = float(dialog.z_edit.text())
    radius = float(dialog.radius_edit.text())
    subdivision = dialog.subdivision_spin.value()
    top_half = dialog.top_half_check.isChecked()

    # Generate icosphere points
    points = generate_icosphere(radius, subdivision, top_half)

    # Translate to center
    translated_points = [[p[0] + x, p[1] + y, p[2] + z] for p in points]

    # Create temporary PLY file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.ply', delete=False) as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(translated_points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        for p in translated_points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")
        temp_path = f.name

    # Import points as a new point cloud
    chunk.importPointCloud(temp_path, format=Metashape.PointCloudFormatPLY)

    # Clean up
    os.unlink(temp_path)

    print(f"Generated icosphere point cloud with {len(translated_points)} points at center ({x}, {y}, {z}), radius {radius}, subdivision {subdivision}, top_half {top_half}")