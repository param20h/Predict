"""
PREDICT - DICOM / NIfTI Data Loader
Handles loading CT scans from DICOM series, NIfTI files, and COCA dataset XML annotations.
"""

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)


def load_dicom_series(directory: str) -> Tuple[np.ndarray, Dict]:
    """Load a DICOM series from a directory into a 3D NumPy array.

    Args:
        directory: Path to directory containing DICOM files.

    Returns:
        Tuple of (volume, metadata) where:
            - volume: 3D numpy array (slices, H, W) in Hounsfield Units
            - metadata: dict with pixel_spacing, slice_thickness, etc.
    """
    import pydicom
    import SimpleITK as sitk

    directory = Path(directory)

    # Use SimpleITK for robust DICOM series loading
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(str(directory))

    if len(dicom_files) == 0:
        raise FileNotFoundError(f"No DICOM series found in: {directory}")

    reader.SetFileNames(dicom_files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()

    image = reader.Execute()

    # Convert to numpy (SimpleITK uses z, y, x ordering → slices, H, W)
    volume = sitk.GetArrayFromImage(image).astype(np.float32)

    # Extract metadata
    spacing = image.GetSpacing()  # (x, y, z) in mm
    origin = image.GetOrigin()

    # Also read first DICOM for additional metadata
    ds = pydicom.dcmread(dicom_files[0], stop_before_pixels=True)

    metadata = {
        "pixel_spacing": [spacing[0], spacing[1]],  # mm
        "slice_thickness": spacing[2],  # mm
        "origin": list(origin),
        "shape": volume.shape,
        "num_slices": volume.shape[0],
        "patient_id": getattr(ds, "PatientID", "unknown"),
        "modality": getattr(ds, "Modality", "CT"),
        "kvp": getattr(ds, "KVP", None),
        "series_description": getattr(ds, "SeriesDescription", ""),
        "source_dir": str(directory),
    }

    return volume, metadata


def load_nifti(filepath: str) -> Tuple[np.ndarray, Dict]:
    """Load a NIfTI file into a 3D NumPy array.

    Args:
        filepath: Path to .nii or .nii.gz file.

    Returns:
        Tuple of (volume, metadata).
    """
    import nibabel as nib

    filepath = Path(filepath)
    nii = nib.load(str(filepath))
    volume = nii.get_fdata().astype(np.float32)

    # NIfTI is typically (H, W, D) — transpose to (D, H, W) for consistency
    if volume.ndim == 3:
        volume = np.transpose(volume, (2, 0, 1))

    affine = nii.affine
    voxel_sizes = nib.affines.voxel_sizes(affine)

    metadata = {
        "pixel_spacing": [float(voxel_sizes[0]), float(voxel_sizes[1])],
        "slice_thickness": float(voxel_sizes[2]),
        "affine": affine.tolist(),
        "shape": volume.shape,
        "num_slices": volume.shape[0],
        "source_file": str(filepath),
    }

    return volume, metadata


def load_scan(path: str) -> Tuple[np.ndarray, Dict]:
    """Auto-detect format and load a CT scan.

    Args:
        path: Path to DICOM directory or NIfTI file.

    Returns:
        Tuple of (volume, metadata).
    """
    path = Path(path)

    if path.is_dir():
        return load_dicom_series(str(path))
    elif path.suffix in (".nii", ".gz"):
        return load_nifti(str(path))
    else:
        raise ValueError(
            f"Unsupported format: {path.suffix}. "
            "Expected a DICOM directory or .nii/.nii.gz file."
        )


def parse_coca_xml_annotation(xml_path: str) -> Dict[str, np.ndarray]:
    """Parse COCA dataset XML annotation file to extract calcium segmentation masks.

    The COCA dataset stores calcium annotations in XML format with coordinates
    defining calcium regions per coronary artery.

    Args:
        xml_path: Path to the XML annotation file.

    Returns:
        Dictionary mapping slice indices to binary mask arrays.
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = {}

    # Parse each annotation element
    for image_elem in root.iter("image"):
        slice_idx = image_elem.get("id", None)
        if slice_idx is not None:
            slice_idx = int(slice_idx)

        polygons = []
        for polygon in image_elem.iter("polygon"):
            points_str = polygon.get("points", "")
            label = polygon.get("label", "calcium")

            if not points_str:
                continue

            # Parse "x1,y1;x2,y2;..." format
            points = []
            for pt in points_str.split(";"):
                pt = pt.strip()
                if "," in pt:
                    x, y = pt.split(",")
                    points.append((float(x.strip()), float(y.strip())))

            if points:
                polygons.append({"label": label, "points": points})

        if slice_idx is not None and polygons:
            annotations[slice_idx] = polygons

    return annotations


def create_mask_from_polygons(
    polygons: List[Dict],
    height: int,
    width: int,
) -> np.ndarray:
    """Convert polygon annotations to a binary mask.

    Args:
        polygons: List of polygon dicts with 'points' key.
        height: Image height.
        width: Image width.

    Returns:
        Binary mask (H, W) with 1 for calcium, 0 for background.
    """
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)

    for poly in polygons:
        pts = np.array(poly["points"], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], color=1)

    return mask


def discover_coca_dataset(data_dir: str) -> List[Dict]:
    """Discover and pair CT scans with their annotations in the COCA dataset.

    Args:
        data_dir: Root directory of the downloaded COCA dataset.

    Returns:
        List of dicts, each with 'scan_dir', 'annotation_path', 'patient_id'.
    """
    data_dir = Path(data_dir)
    samples = []

    # Walk through the dataset to find DICOM directories and matching XMLs
    for root, dirs, files in os.walk(data_dir):
        root_path = Path(root)

        # Check if this directory contains DICOM files
        dcm_files = [f for f in files if f.lower().endswith(".dcm")]
        xml_files = [f for f in files if f.lower().endswith(".xml")]

        if dcm_files:
            # Try to find matching annotation XML
            # COCA stores annotations in XML files alongside or above DICOM dirs
            annotation = None
            for xml_file in xml_files:
                annotation = str(root_path / xml_file)
                break

            # Also check parent directory for XML
            if annotation is None:
                parent_xmls = list(root_path.parent.glob("*.xml"))
                if parent_xmls:
                    annotation = str(parent_xmls[0])

            patient_id = root_path.name

            samples.append({
                "scan_dir": str(root_path),
                "annotation_path": annotation,
                "patient_id": patient_id,
                "num_slices": len(dcm_files),
            })

    print(f"[PREDICT] Discovered {len(samples)} scans in {data_dir}")
    print(f"[PREDICT] With annotations: {sum(1 for s in samples if s['annotation_path'])} scans")

    return samples


if __name__ == "__main__":
    """CLI: Discover and summarize dataset."""
    import sys
    from src.config import get_config

    config = get_config()
    data_dir = config["paths"]["data_raw"]

    if len(sys.argv) > 1:
        data_dir = sys.argv[1]

    samples = discover_coca_dataset(data_dir)
    for s in samples[:5]:
        print(f"  Patient: {s['patient_id']}, Slices: {s['num_slices']}, "
              f"Annotation: {'Yes' if s['annotation_path'] else 'No'}")
