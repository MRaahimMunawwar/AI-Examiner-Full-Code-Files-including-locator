# Locator Engine Manual Test Workspace

This folder is for testing the C++ locator/crop engine with new exam pages without touching the main dataset.

## Folder layout

```text
locator_engine/
├── pages/              Put new JPG/PNG/BMP exam pages here
├── boxes/              Put question/answer box JSON files here
├── homographies/       Put 3x3 warp/deskew matrix files here
├── outputs/            Generated processed pages and crops
├── run.cmd             Menu-driven launcher
└── README.md
```

## Required box format

Use pixel coordinates, not normalized 0–1000 coordinates:

```json
[
  {
    "id": "q1_answer",
    "x1": 250,
    "y1": 900,
    "x2": 1800,
    "y2": 1300,
    "gap": 70
  }
]
```

Rules:

- Coordinates are `[x1, y1, x2, y2]`.
- `x2` and `y2` are exclusive.
- IDs must be unique.
- `gap` is optional.
- If `gap` is omitted, the engine estimates the free space above each box from the other boxes.
- The engine crops raw pixels from the processed page.

## Homography format

A homography file contains nine numbers:

```text
1 0 0
0 1 0
0 0 1
```

The matrix maps source coordinates to destination coordinates.

## Run

Double-click:

```text
run.cmd
```

Or from Command Prompt:

```cmd
"C:\Users\MAAZ MUNAWER\OneDrive - FAST National University\Documents\CS Master File\FYP\locator_engine\run.cmd"
```

All outputs are written under:

```text
FYP\locator_engine\outputs\
```

No file in the main dataset is modified by this launcher.
