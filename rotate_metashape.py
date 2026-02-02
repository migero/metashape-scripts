import Metashape
import math

doc = Metashape.app.document
chunk = doc.chunk

# Rotation: -90 degrees around X axis
angle = -math.pi / 2

R = Metashape.Matrix([
    [1, 0,               0,              0],
    [0, math.cos(angle), -math.sin(angle), 0],
    [0, math.sin(angle),  math.cos(angle), 0],
    [0, 0,               0,              1]
])

# Apply transform
chunk.transform.matrix = R * chunk.transform.matrix

print("Chunk rotated: Z-up → Y-up")
