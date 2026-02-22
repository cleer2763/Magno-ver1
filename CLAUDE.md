# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Magno_ver1 converts raster segmentation masks into vector geometric data (line segments with coordinates) for BIM integration. While Magno_ver0 relied on LLM agents to analyze masks, ver1 uses OpenCV-based computer vision for precise wall coordinate extraction.

This project sits in the middle of the 2Dto3D pipeline:

**FloorPlanSegNet** (segmentation) → **Magno_ver1** (vectorization) → **MasterJson v3.0** (BIM data)

## Pipeline Vision

| Stage | Module | Status | Input → Output |
|-------|--------|--------|----------------|
| 1 | `contour_preprocess/` | Done | Binary wall mask → 1px centerline skeleton |
| 2 | `line_vectorize/` | Done | 1px centerline → pixel coordinate line segments `[(x1,y1,x2,y2), ...]` |
| 3 | Coordinate conversion | Planned | Pixel coordinates → mm coordinates (scale calibration) |
| 4 | JSON export | Planned | mm coordinates → MasterJson v3.0 walls `{startPoint, endPoint}` |

## Module Documentation

Each module has its own `CLAUDE.md` with detailed pipeline, parameters, and usage:

- **`contour_preprocess/CLAUDE.md`** — 6-stage wall centerline extraction pipeline
- **`line_vectorize/CLAUDE.md`** — Skeleton vectorization and coordinate extraction pipeline

## Upstream: FloorPlanSegNet

- **Location**: `C:\Users\dhbae\Desktop\FloorPlanSegNet`
- **Produces**: STR wall segmentation masks (binary: white=wall, black=background)
- **File naming**: `*_STR_Result.png`
- **Workflow**: Copy STR results into `contour_preprocess/input_wall/`, then run pipeline

## Downstream: MasterJson v3.0

The target output format for Revit BIM integration. Walls are represented as line segments:

```json
{
  "walls": [
    {
      "id": "w_1f_01",
      "geometry": {
        "startPoint": { "x": 0.0, "y": 0.0, "z": 0.0 },
        "endPoint": { "x": 10000.0, "y": 0.0, "z": 0.0 }
      }
    }
  ]
}
```

- Coordinates in mm, z=0.0 (relative elevation from floor level)
- Wall thickness is global (`levelSettings.wallThickness`), not per-wall
- Schema reference: `Magno/master_json_frame/proto_type/MasterJson_schema.json`

## Directory Structure

```
Magno_ver1/
├── CLAUDE.md                          # Project-level guidance (this file)
├── .gitignore
├── .mcp.json
├── input/                             # Source floor plan images
│   └── SystemPlan_1F.png
├── contour_preprocess/                # Stage 1: Centerline extraction
│   ├── CLAUDE.md                      # Module-level guidance
│   ├── wall_centerline.py             # 6-stage pipeline script
│   ├── input_wall/                    # STR wall masks (8 PNGs)
│   └── runs/                          # Pipeline run results
└── line_vectorize/                    # Stage 2: Skeleton vectorization
    ├── CLAUDE.md                      # Module-level guidance
    ├── skeleton_vectorize.py          # Graph-based vectorization pipeline
    └── runs/                          # Pipeline run results
```

## Key Dependencies

```
opencv-contrib-python>=4.8.0  # Required for cv2.ximgproc.thinning (Zhang-Suen)
numpy>=1.24.0
```

Fallback: If `cv2.ximgproc` is unavailable, `skimage.morphology.skeletonize` is used automatically.

## Architecture Notes

### Path Resolution
All scripts use `Path(__file__).resolve().parent` for path resolution, making them relocatable.

### Image Format
- Input: Binary grayscale PNG (white=255 wall, black=0 background)
- Auto-thresholded at 127 for safety
- Output: Binary 1px skeleton (white=centerline, black=background), strictly 0/255

### Scale Calibration (Future Challenge)
Converting pixel coordinates to mm requires knowing the drawing scale. FloorPlanSegNet outputs are at model resolution (640x448), not original drawing resolution. Scale factor determination is a key design challenge for Stage 3.
