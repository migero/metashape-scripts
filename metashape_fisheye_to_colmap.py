#!/usr/bin/env python3
"""
Metashape fisheye XML → COLMAP converter

- Reads Metashape XML camera poses (fisheye capture) and optional PLY.
- For each fisheye frame, creates four 100° undistorted rectilinear views
  with specified rotations to cover the 185° fisheye FOV with overlap.
- Saves crops under <output>/images/.
- Writes COLMAP-compatible cameras.txt, images.txt, and points3D.txt.

Usage example:
    python metashape_fisheye_to_colmap.py \
        --images ./fisheye/ \
        --xml ./cameras.xml \
        --output ./colmap_dataset/ \
        --ply ./dense.ply \
        --masks ./masks/
"""

import argparse
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

try:
    import open3d as o3d

    HAS_OPEN3D = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_OPEN3D = False


# Cache for remap maps to avoid recomputing for each image
_REMAP_CACHE = {}


def find_param(calib_xml: ET.Element, param_name: str) -> float:
    """Find a parameter in calibration XML, return 0.0 if not found."""
    param = calib_xml.find(param_name)
    if param is not None and param.text:
        return float(param.text)
    return 0.0


def parse_metashape_xml(xml_path: Path) -> Dict[str, Any]:
    """Parse Metashape XML and return sensors, components, and cameras."""
    xml_tree = ET.parse(xml_path)
    root = xml_tree.getroot()
    chunk = root[0]
    sensors = chunk.find("sensors")

    if sensors is None:
        raise ValueError("No sensors found in Metashape XML")

    calibrated_sensors = [
        sensor for sensor in sensors.iter("sensor")
        if sensor.find("calibration")
    ]
    if not calibrated_sensors:
        raise ValueError("No calibrated sensor found in Metashape XML")

    sensor_dict: Dict[str, Dict[str, float]] = {}
    for sensor in calibrated_sensors:
        s: Dict[str, float] = {}
        resolution = sensor.find("resolution")
        if resolution is None:
            raise ValueError("Resolution not found in Metashape XML")

        s["w"] = int(resolution.get("width"))
        s["h"] = int(resolution.get("height"))

        calib = sensor.find("calibration")
        if calib is None:
            raise ValueError("Calibration not found in sensor")

        f = calib.find("f")
        if f is None or f.text is None:
            raise ValueError("Focal length not found in Metashape XML")
        s["fl_x"] = s["fl_y"] = float(f.text)
        s["cx"] = find_param(calib, "cx") + s["w"] / 2.0
        s["cy"] = find_param(calib, "cy") + s["h"] / 2.0
        s["k1"] = find_param(calib, "k1")
        s["k2"] = find_param(calib, "k2")
        s["k3"] = find_param(calib, "k3")
        s["k4"] = find_param(calib, "k4")
        s["p1"] = find_param(calib, "p1")
        s["p2"] = find_param(calib, "p2")

        sensor_dict[sensor.get("id")] = s

    components = chunk.find("components")
    component_dict: Dict[str, np.ndarray] = {}
    if components is not None:
        for component in components.iter("component"):
            transform = component.find("transform")
            if transform is None:
                continue

            rotation = transform.find("rotation")
            translation = transform.find("translation")
            scale = transform.find("scale")

            r = np.eye(3) if rotation is None or rotation.text is None else np.array(
                [float(x) for x in rotation.text.split()]).reshape((3, 3))
            t = np.zeros(3) if translation is None or translation.text is None else np.array(
                [float(x) for x in translation.text.split()])
            s = 1.0 if scale is None or scale.text is None else float(scale.text)

            m = np.eye(4)
            m[:3, :3] = r
            m[:3, 3] = t / s
            component_dict[component.get("id")] = m

    cameras = chunk.find("cameras")
    if cameras is None:
        raise ValueError("No cameras found in Metashape XML")

    return {
        "sensor_dict": sensor_dict,
        "component_dict": component_dict,
        "cameras": cameras,
    }


def get_crop_rotation_matrix(crop_index: int) -> np.ndarray:

    rotations_xyz_deg = [
        (0, 42, 0),   # crop 0
        (0, -42, 0),  # crop 1
        (-42, 0, 0),    # crop 2
        (42, 0, 0),   # crop 3
    ]
    
    rx_deg, ry_deg, rz_deg = rotations_xyz_deg[crop_index]
    
    # Convert to radians
    rx = np.radians(rx_deg)
    ry = np.radians(ry_deg)
    rz = np.radians(rz_deg)
    
    # Rotation matrices for each axis (intrinsic/body-fixed rotations)
    # Blender uses intrinsic XYZ order, which equals extrinsic ZYX
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)]
    ])
    
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1]
    ])
    
    # Intrinsic XYZ = Extrinsic ZYX (apply from right to left)
    # We want to transform rays from output camera to fisheye camera
    R = Rx @ Ry @ Rz
    return R


def quaternion_from_matrix(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to normalized quaternion (x, y, z, w)."""
    trace = np.trace(R)
    if trace > 0:
        S = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / S
        x = (R[2, 1] - R[1, 2]) * S
        y = (R[0, 2] - R[2, 0]) * S
        z = (R[1, 0] - R[0, 1]) * S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S

    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def get_remap_maps(
    crop_index: int,
    sensor_params: Dict[str, float],
    crop_size: int,
    fov_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Get or compute cached remap maps for given parameters."""
    # Create cache key from parameters
    cache_key = (
        crop_index,
        crop_size,
        fov_deg,
        sensor_params["fl_x"],
        sensor_params["fl_y"],
        sensor_params["cx"],
        sensor_params["cy"],
        sensor_params.get("k1", 0.0),
        sensor_params.get("k2", 0.0),
        sensor_params.get("k3", 0.0),
        sensor_params.get("k4", 0.0),
        sensor_params.get("p1", 0.0),
        sensor_params.get("p2", 0.0),
    )
    
    if cache_key in _REMAP_CACHE:
        return _REMAP_CACHE[cache_key]
    
    # Compute maps
    w_out = h_out = crop_size
    fx_out = fy_out = (w_out / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx_out = cy_out = (w_out - 1) / 2.0
    
    u, v = np.meshgrid(np.arange(w_out, dtype=np.float32), np.arange(h_out, dtype=np.float32))
    
    x = (u - cx_out) / fx_out
    y = (v - cy_out) / fy_out
    z = np.ones_like(x)
    
    dirs = np.stack([x, y, z], axis=-1)
    norm = np.sqrt((dirs * dirs).sum(axis=-1, keepdims=True))
    dirs = dirs / norm
    
    R = get_crop_rotation_matrix(crop_index).astype(np.float32)
    dirs = dirs @ R.T
    
    theta = np.arctan2(np.sqrt(dirs[..., 0]**2 + dirs[..., 1]**2), dirs[..., 2])
    phi = np.arctan2(dirs[..., 1], dirs[..., 0])
    
    fx = sensor_params["fl_x"]
    fy = sensor_params["fl_y"]
    cx = sensor_params["cx"]
    cy = sensor_params["cy"]
    k1 = sensor_params.get("k1", 0.0)
    k2 = sensor_params.get("k2", 0.0)
    k3 = sensor_params.get("k3", 0.0)
    k4 = sensor_params.get("k4", 0.0)
    p1 = sensor_params.get("p1", 0.0)
    p2 = sensor_params.get("p2", 0.0)
    
    r = theta
    r2 = r * r
    r4 = r2 * r2
    r6 = r2 * r4
    r8 = r4 * r4
    radial_distortion = 1.0 + k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8
    r_d = r * radial_distortion
    
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    x_d = r_d * cos_phi
    y_d = r_d * sin_phi
    
    x_d = x_d + (2 * p1 * x_d * y_d + p2 * (r2 + 2 * x_d**2))
    y_d = y_d + (p1 * (r2 + 2 * y_d**2) + 2 * p2 * x_d * y_d)
    
    map_x = (fx * x_d + cx).astype(np.float32)
    map_y = (fy * y_d + cy).astype(np.float32)
    
    # Ensure maps are C-contiguous
    map_x = np.ascontiguousarray(map_x)
    map_y = np.ascontiguousarray(map_y)
    
    _REMAP_CACHE[cache_key] = (map_x, map_y)
    return map_x, map_y


def crop_and_save_fisheye(
    image_path: str,
    crop_index: int,
    sensor_params: Dict[str, float],
    crop_size: int,
    output_image_path: str,
    fov_deg: float = 100.0,
    mask_image_path: Optional[str] = None,
    output_mask_path: Optional[str] = None,
) -> Tuple[int, str, str]:
    """Crop fisheye image using undistortion and rotation, save to file. 
    Also crop mask if provided. Returns (crop_index, output_name, output_path)."""
    # Use cached remap maps for performance
    map_x, map_y = get_remap_maps(crop_index, sensor_params, crop_size, fov_deg)
    
    # Load image with cv2 (faster than PIL for JPEG)
    fisheye_np = cv2.imread(image_path)
    if fisheye_np is None:
        raise ValueError(f"Failed to load image: {image_path}")
    fisheye_np = cv2.cvtColor(fisheye_np, cv2.COLOR_BGR2RGB)
    
    # Apply remap
    cropped_np = cv2.remap(
        fisheye_np,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    
    # Save with cv2 (faster than PIL for JPEG)
    cropped_bgr = cv2.cvtColor(cropped_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_image_path, cropped_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    # Crop and save mask if provided
    if mask_image_path is not None and output_mask_path is not None:
        mask_np = cv2.imread(mask_image_path, cv2.IMREAD_GRAYSCALE)
        if mask_np is not None:
            cropped_mask_np = cv2.remap(
                mask_np,
                map_x,
                map_y,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            cv2.imwrite(output_mask_path, cropped_mask_np)
    
    output_name = Path(output_image_path).name
    return (crop_index, output_name, output_image_path)


def crop_fisheye_direction(
    fisheye_image: Image.Image,
    crop_index: int,
    sensor_params: Dict[str, float],
    crop_size: int,
    fov_deg: float = 100.0,
) -> Image.Image:
    """Create undistorted rectilinear crop from fisheye image at specified rotation."""
    # Output rectilinear camera parameters
    w_out = h_out = crop_size
    fx_out = fy_out = (w_out / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx_out = cy_out = (w_out - 1) / 2.0
    
    # Create output pixel grid
    u, v = np.meshgrid(np.arange(w_out, dtype=np.float32), np.arange(h_out, dtype=np.float32))
    
    # Convert to normalized camera coordinates
    x = (u - cx_out) / fx_out
    y = (v - cy_out) / fy_out
    z = np.ones_like(x)
    
    # 3D direction vectors in output camera frame
    dirs = np.stack([x, y, z], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    
    # Apply rotation to align with fisheye camera's view
    R = get_crop_rotation_matrix(crop_index).astype(np.float32)
    dirs = dirs @ R.T
    
    # Project to fisheye coordinates
    # Get angle from optical axis
    theta = np.arctan2(np.sqrt(dirs[..., 0]**2 + dirs[..., 1]**2), dirs[..., 2])
    phi = np.arctan2(dirs[..., 1], dirs[..., 0])
    
    # Fisheye distortion parameters
    fx = sensor_params["fl_x"]
    fy = sensor_params["fl_y"]
    cx = sensor_params["cx"]
    cy = sensor_params["cy"]
    k1 = sensor_params.get("k1", 0.0)
    k2 = sensor_params.get("k2", 0.0)
    k3 = sensor_params.get("k3", 0.0)
    k4 = sensor_params.get("k4", 0.0)
    p1 = sensor_params.get("p1", 0.0)
    p2 = sensor_params.get("p2", 0.0)
    
    # Radial distance (equidistant fisheye model)
    r = theta
    
    # Apply distortion
    r2 = r * r
    r4 = r2 * r2
    r6 = r4 * r2
    r8 = r4 * r4
    radial_distortion = 1.0 + k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8
    
    # Distorted radius
    r_d = r * radial_distortion
    
    # Convert to fisheye pixel coordinates
    x_d = r_d * np.cos(phi)
    y_d = r_d * np.sin(phi)
    
    # Apply tangential distortion
    x_d = x_d + (2 * p1 * x_d * y_d + p2 * (r2 + 2 * x_d**2))
    y_d = y_d + (p1 * (r2 + 2 * y_d**2) + 2 * p2 * x_d * y_d)
    
    # Map to pixel coordinates
    map_x = fx * x_d + cx
    map_y = fy * y_d + cy
    
    # Remap
    fisheye_np = np.array(fisheye_image)
    sampled = cv2.remap(
        fisheye_np,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0) if len(fisheye_np.shape) == 3 else 0,
    )
    
    return Image.fromarray(sampled)


def convert_metashape_fisheye_to_colmap(
    images_dir: Path,
    xml_path: Path,
    output_dir: Optional[Path] = None,
    ply_path: Optional[Path] = None,
    crop_size: int = 512,
    fov_deg: float = 100.0,
    max_images: Optional[int] = None,
    verbose: bool = True,
    num_workers: int = 4,
    skip_component_transform_for_ply: bool = True,
    masks_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Convert Metashape fisheye data to COLMAP format."""
    if output_dir is None:
        output_dir = xml_path.parent

    output_dir.mkdir(parents=True, exist_ok=True)
    images_output_dir = output_dir / "images"
    images_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create masks directory if masks are provided
    masks_output_dir = None
    if masks_dir is not None:
        masks_output_dir = output_dir / "masks"
        masks_output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Parsing Metashape XML: {xml_path}")

    xml_data = parse_metashape_xml(xml_path)
    sensor_dict = xml_data["sensor_dict"]
    component_dict = xml_data["component_dict"]
    cameras_xml = xml_data["cameras"]

    image_extensions = [".jpg", ".jpeg", ".png", ".tiff", ".tif", ".webp"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_dir.glob(f"*{ext}"))

    image_filename_map = {img_path.stem: img_path for img_path in image_files}
    image_filename_map.update({img_path.name: img_path for img_path in image_files})

    if verbose:
        print(f"Found {len(image_files)} fisheye images in {images_dir}")
        print(f"Component dict size: {len(component_dict)}")
        if component_dict:
            for comp_id, comp_mat in component_dict.items():
                print(f"  Component '{comp_id}': {comp_mat}")

    camera_id = 1  # single shared intrinsic entry
    fx = fy = (crop_size / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx = cy = crop_size / 2.0
    cameras_colmap = {
        camera_id: {
            "width": crop_size,
            "height": crop_size,
            "model": "PINHOLE",
            "params": [fx, fy, cx, cy],
        }
    }

    images_colmap: Dict[int, Dict[str, Any]] = {}
    image_id = 1
    processed_images = 0
    processed_cameras = 0
    num_skipped = 0
    num_crops = 4

    # Collect all crop tasks for parallel processing
    crop_tasks = []
    camera_metadata = []

    for camera in cameras_xml.iter("camera"):
        if max_images is not None and processed_cameras >= max_images:
            break
        camera_label = camera.get("label")
        if not camera_label:
            continue

        if camera_label not in image_filename_map:
            camera_label_no_ext = camera_label.split(".")[0]
            if camera_label_no_ext not in image_filename_map:
                if verbose:
                    print(f"  Skipping {camera_label}: no matching image")
                num_skipped += 1
                continue
            camera_label = camera_label_no_ext

        sensor_id = camera.get("sensor_id")
        if sensor_id not in sensor_dict:
            if verbose:
                print(f"  Skipping {camera_label}: no sensor calibration")
            num_skipped += 1
            continue

        transform_elem = camera.find("transform")
        if transform_elem is None or transform_elem.text is None:
            if verbose:
                print(f"  Skipping {camera_label}: no transform")
            num_skipped += 1
            continue

        transform = np.array([float(x) for x in transform_elem.text.split()]).reshape((4, 4))

        component_id = camera.get("component_id")
        if component_id in component_dict:
            transform = component_dict[component_id] @ transform
            if verbose and processed_cameras == 0:
                print(f"First camera '{camera_label}' component_id: {component_id} (found in component_dict)")
        elif verbose and processed_cameras == 0:
            print(f"First camera '{camera_label}' component_id: {component_id} (NOT found in component_dict)")

        src_image_path = image_filename_map[camera_label]
        try:
            test_img = Image.open(src_image_path)
            test_img.close()
        except Exception as exc:
            if verbose:
                print(f"  Skipping {camera_label}: failed to load image ({exc})")
            num_skipped += 1
            continue

        R_c2w = transform[:3, :3]
        t_c2w = transform[:3, 3]
        sensor_params = sensor_dict[sensor_id]

        base_name = Path(camera_label).stem

        if verbose and processed_cameras == 0:
            print(f"First valid camera '{camera_label}':")
            print(f"  Raw transform (after component): \n{transform}")
            print(f"  R_c2w:\n{R_c2w}")
            print(f"  t_c2w: {t_c2w}")
            print(f"  Sensor params: {sensor_params}")

        # Queue tasks for each crop
        for crop_idx in range(num_crops):
            output_image_name = f"{base_name}_crop{crop_idx}.jpg"
            output_image_path = str(images_output_dir / output_image_name)
            
            # Determine mask paths
            mask_file_path = None
            output_mask_path = None
            if masks_dir is not None:
                mask_file_path = str(masks_dir / Path(src_image_path).name)
                output_mask_name = output_image_name.replace(".jpg", ".png")
                output_mask_path = str(masks_output_dir / output_mask_name)
            
            crop_tasks.append((
                str(src_image_path),
                crop_idx,
                sensor_params,
                crop_size,
                output_image_path,
                fov_deg,
                mask_file_path,
                output_mask_path,
            ))
            camera_metadata.append((base_name, crop_idx, R_c2w, t_c2w))

        processed_cameras += 1

    # Process crops in parallel
    if crop_tasks:
        skipped_crops = 0
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = []
            for task in crop_tasks:
                (src_image_path, crop_idx, sensor_params, crop_size_val, 
                 output_image_path, fov_deg_val, mask_file_path, output_mask_path) = task
                
                # Skip if output files already exist
                if Path(output_image_path).exists():
                    skip = True
                    if masks_dir is not None and output_mask_path:
                        if not Path(output_mask_path).exists():
                            skip = False
                    if skip:
                        skipped_crops += 1
                        continue
                
                futures.append(
                    executor.submit(
                        crop_and_save_fisheye,
                        src_image_path,
                        crop_idx,
                        sensor_params,
                        crop_size_val,
                        output_image_path,
                        fov_deg_val,
                        mask_file_path,
                        output_mask_path,
                    )
                )
            
            # Process with progress bar
            if verbose:
                desc = "Cropping images"
                if skipped_crops > 0:
                    desc = f"Cropping images ({skipped_crops} skipped)"
                pbar = tqdm(total=len(futures), desc=desc, unit="img")
            
            for idx, future in enumerate(futures):
                try:
                    future.result()
                except Exception as exc:
                    if verbose:
                        tqdm.write(f"  Error processing crop {idx}: {exc}")
                    continue
                finally:
                    if verbose:
                        pbar.update(1)
            
            if verbose:
                pbar.close()

    # Build images_colmap from results
    for idx, (base_name, crop_idx, R_c2w, t_c2w) in enumerate(camera_metadata):
        output_image_name = f"{base_name}_crop{crop_idx}.jpg"
        
        R_crop = get_crop_rotation_matrix(crop_idx)
        R_c2w_crop = R_c2w @ R_crop
        
        R_w2c = R_c2w_crop.T
        t_w2c = -R_w2c @ t_c2w
        q = quaternion_from_matrix(R_w2c)

        images_colmap[image_id] = {
            "quat": q,
            "tvec": t_w2c,
            "camera_id": camera_id,
            "name": output_image_name,
        }
        image_id += 1
        processed_images += 1

    if verbose:
        print(f"Processed {processed_images} cropped images")
        if max_images is not None:
            print(f"  (Stopped after {processed_cameras} source images due to --max-images)")
        if num_skipped > 0:
            print(f"Skipped {num_skipped} camera(s) with missing data")

    cameras_txt = output_dir / "cameras.txt"
    with open(cameras_txt, "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(cameras_colmap)}\n")
        for cam_id, cam_data in cameras_colmap.items():
            params_str = " ".join(str(p) for p in cam_data["params"])
            f.write(
                f"{cam_id} {cam_data['model']} {cam_data['width']} {cam_data['height']} {params_str}\n"
            )

    images_txt = output_dir / "images.txt"
    with open(images_txt, "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(images_colmap)}\n")
        for img_id in sorted(images_colmap.keys()):
            img_data = images_colmap[img_id]
            q = img_data["quat"]
            t = img_data["tvec"]
            f.write(
                f"{img_id} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {img_data['camera_id']} {img_data['name']}\n"
            )
            f.write(" \n")

    points3d_data = []
    if ply_path is not None and ply_path.exists() and HAS_OPEN3D:
        if verbose:
            print(f"Processing point cloud: {ply_path}")

        pc = o3d.io.read_point_cloud(str(ply_path))
        points3d = np.asarray(pc.points)
        colors = np.asarray(pc.colors) if pc.has_colors() else None

        comp_transform = None
        if len(component_dict) == 1:
            comp_transform = next(iter(component_dict.values()))
        elif len(component_dict) > 1:
            comp_transform = next(iter(component_dict.values()))
            if verbose:
                print("  Multiple components detected; using the first component transform")

        if comp_transform is not None and not skip_component_transform_for_ply:
            if verbose:
                print(f"  Component transform being applied to points:")
                print(f"    Comp transform:\n{comp_transform}")
            points_h = np.hstack([points3d, np.ones((len(points3d), 1))])
            points3d_original = points3d.copy()
            points3d = (comp_transform @ points_h.T).T[:, :3]
            if verbose:
                print(f"    First 3 points before: {points3d_original[:3]}")
                print(f"    First 3 points after: {points3d[:3]}")
        elif skip_component_transform_for_ply and verbose:
            print(f"  Skipping component transform for PLY (--skip-component-transform-for-ply enabled)")

        for idx, point in enumerate(points3d, start=1):
            x, y, z = point
            if colors is not None:
                r = int(colors[idx - 1, 0] * 255)
                g = int(colors[idx - 1, 1] * 255)
                b = int(colors[idx - 1, 2] * 255)
            else:
                r = g = b = 128
            r = max(0, min(255, r))
            g = max(0, min(255, g))
            b = max(0, min(255, b))
            points3d_data.append((idx, x, y, z, r, g, b, 0.0, ""))

        output_ply = output_dir / "points3D.ply"
        pc.points = o3d.utility.Vector3dVector(points3d)
        o3d.io.write_point_cloud(str(output_ply), pc)
        if verbose:
            print(f"  Wrote transformed point cloud to {output_ply}")
    elif ply_path is not None and not HAS_OPEN3D:
        if verbose:
            print("open3d is not installed; skipping PLY to points3D.txt conversion")

    points3d_txt = output_dir / "points3D.txt"
    with open(points3d_txt, "w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(points3d_data)}\n")
        for pid, x, y, z, r, g, b, err, track in points3d_data:
            f.write(f"{pid} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} {err} {track}\n")

    if verbose:
        print(f"Wrote cameras.txt, images.txt, points3D.txt to {output_dir}")

    return {
        "num_images": len(images_colmap),
        "num_cameras": len(cameras_colmap),
        "num_skipped": num_skipped,
        "num_points3d": len(points3d_data),
        "crop_size": crop_size,
        "output_dir": str(output_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Metashape fisheye XML to COLMAP format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--images", type=Path, required=True, help="Directory with fisheye images")
    parser.add_argument("--xml", type=Path, required=True, help="Path to Metashape cameras.xml")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (COLMAP layout)")
    parser.add_argument("--ply", type=Path, default=None, help="Optional PLY to export points3D.txt")
    parser.add_argument("--crop-size", type=int, default=1920, help="Crop size for undistorted views")
    parser.add_argument("--fov-deg", type=float, default=100.0, help="Horizontal FoV for rectilinear crops")
    parser.add_argument("--max-images", type=int, default=10000, help="Optional limit on number of fisheye images to process")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of worker processes for parallel image cropping")
    parser.add_argument("--masks", type=Path, default=None, help="Optional directory with fisheye mask images (same names as images)")
    parser.add_argument("--apply-component-transform-for-ply", action="store_true", default=False, help="Apply component transform for PLY")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")

    args = parser.parse_args()

    if not args.images.is_dir():
        print(f"Error: Images directory not found: {args.images}")
        return 1
    if not args.xml.is_file():
        print(f"Error: XML file not found: {args.xml}")
        return 1
    if args.ply and not args.ply.is_file():
        print(f"Error: PLY file not found: {args.ply}")
        return 1
    if args.masks and not args.masks.is_dir():
        print(f"Error: Masks directory not found: {args.masks}")
        return 1

    try:
        result = convert_metashape_fisheye_to_colmap(
            images_dir=args.images,
            xml_path=args.xml,
            output_dir=args.output,
            ply_path=args.ply,
            crop_size=args.crop_size,
            fov_deg=args.fov_deg,
            max_images=args.max_images,
            num_workers=args.num_workers,
            skip_component_transform_for_ply=not args.apply_component_transform_for_ply,
            verbose=not args.quiet,
            masks_dir=args.masks,
        )
        if not args.quiet:
            print("\nConversion complete!")
            print(f"  Cropped images: {result['num_images']}")
            print(f"  Cameras: {result['num_cameras']}")
            print(f"  Points3D: {result['num_points3d']}")
            print(f"  Skipped: {result['num_skipped']}")
            print(f"  Crop size: {result['crop_size']}x{result['crop_size']}")
            print(f"  Output: {result['output_dir']}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
