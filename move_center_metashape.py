import Metashape

doc = Metashape.app.document
chunk = doc.chunk

if not chunk.transform:
    raise RuntimeError("Chunk has no transform")

T = chunk.transform.matrix
T_inv = T.inv()

# Collect camera centers in world coordinates
centers_world = []

for cam in chunk.cameras:
    if not cam.transform:
        continue
    centers_world.append(cam.center)

if not centers_world:
    raise RuntimeError("No camera centers found")

# Compute average center in world space
center_world = Metashape.Vector([0, 0, 0])
for c in centers_world:
    center_world += c
center_world /= len(centers_world)

print("World center before shift:", center_world)

# Convert world-space center into chunk-local space
center_local = T_inv.mulp(center_world)

# Build local translation
shift = Metashape.Matrix([
    [1, 0, 0, -center_local.x],
    [0, 1, 0, -center_local.y],
    [0, 0, 1, -center_local.z],
    [0, 0, 0, 1]
])

# Apply correctly
chunk.transform.matrix = T * shift

print("Chunk safely moved near origin")
