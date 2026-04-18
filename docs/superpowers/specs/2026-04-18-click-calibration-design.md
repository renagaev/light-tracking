# Click Calibration Tkinter App Design

Date: 2026-04-18
Project: `light-tracking`
Status: Approved design draft

## Goal

Turn the current prototype into a `tkinter` application with two operating modes:

- `Auto`: keep automatic person tracking and pan control.
- `Calibrate`: let the operator click inside the video scene to aim the light horizontally at that point for calibration.

The calibration mode is horizontal only. It does not need to save screenshots or sessions. It must show the click marker and the clicked point's relative position inside the scene.

## Context

The current codebase mixes camera capture, YOLO detection, scene geometry, pan smoothing, OSC output, and OpenCV display inside `main.py`. It uses:

- camera capture through OpenCV
- YOLO object detection
- ByteTrack tracking
- OSC output through `pythonosc`
- an ROI defined as the lower-right quadrant of the camera frame, with an additional top crop inside that ROI

This structure works for a prototype but is hard to extend with a GUI, calibration mode, or future controls like tilt and presets.

## Recommended Approach

Use a modular architecture that separates the app into:

1. video input
2. tracking and scene analysis
3. calibration and targeting logic
4. light output
5. `tkinter` GUI and overlay rendering

This is more work than wrapping the current loop in `tkinter`, but it is the right tradeoff for maintainability and future expansion.

## Scope

In scope:

- `tkinter` desktop app with live video
- mode switch between `Auto` and `Calibrate`
- continued automatic scene analysis in both modes
- click-to-target horizontal calibration in `Calibrate`
- on-screen visualization of the scene center, click point, and relative position in scene
- OSC pan output through a dedicated controller module
- extraction of pure math helpers for testing

Out of scope:

- vertical aiming / `tilt`
- persistence of calibration clicks or sessions
- recording video or screenshots
- configuration UI for fixtures or network addresses
- multi-camera support

## Architecture

### Module layout

Suggested package layout:

```text
light-tracking/
  app.py
  core/
    video_source.py
    tracking_engine.py
    calibration.py
    light_controller.py
    models.py
  ui/
    tk_app.py
    overlays.py
  tests/
    test_calibration.py
```

### Responsibilities

`core/video_source.py`

- Own camera setup and frame retrieval.
- Report frame dimensions and capture failures.
- Hide raw OpenCV capture details from the rest of the app.

`core/tracking_engine.py`

- Own YOLO and ByteTrack setup.
- Compute the ROI and working ROI.
- Detect TVs and people.
- Derive scene center from the two best TV detections.
- Derive automatic target from the selected person.
- Return a structured frame state without GUI code and without OSC output.

`core/calibration.py`

- Own mode-specific targeting logic.
- Store the last manual click in working-scene coordinates.
- Convert click coordinates into normalized scene position.
- Convert normalized scene position into a target `panAngle`.
- Expose status values for the GUI.

`core/light_controller.py`

- Own OSC client setup and pan message sending.
- Isolate hardware output behind a small interface.
- Surface send failures without crashing the app.

`core/models.py`

- Define shared data structures, for example:
  - `FrameGeometry`
  - `FrameState`
  - `TargetState`
  - `UiState`

`ui/tk_app.py`

- Build the `tkinter` window.
- Schedule frame updates with the Tk event loop.
- Handle mode switching and mouse clicks.
- Convert engine state into visible UI widgets and canvas updates.

`ui/overlays.py`

- Draw scene center, TV markers, auto target, click point, guide lines, and status text.
- Keep rendering concerns out of business logic.

## Data Model

### `FrameState`

Expected fields:

- `frame`: original camera frame
- `roi_bounds`: ROI rectangle in frame coordinates
- `working_roi_bounds`: working ROI rectangle in frame coordinates
- `display_image`: base image prepared for UI rendering
- `tv_centers`: detected TV centers in working ROI coordinates
- `scene_center`: detected scene center in working ROI coordinates, or `None`
- `auto_target`: selected person center in working ROI coordinates, or `None`
- `fps`: latest FPS value
- `warnings`: non-fatal issues relevant to display

### `TargetState`

Expected fields:

- `mode`: `auto` or `calibrate`
- `target_point`: current active target point in working ROI coordinates
- `scene_offset_norm`: normalized X offset from scene center in `[-1.0, 1.0]`
- `pan_raw`: target pan before smoothing
- `pan_smoothed`: final pan to send
- `status_text`: user-facing status line
- `interactive`: whether clicks are currently accepted

## Runtime Flow

For each UI update tick:

1. `VideoSource` reads a frame.
2. `TrackingEngine` computes a new `FrameState`.
3. `CalibrationController` combines `FrameState`, current mode, and last click to produce `TargetState`.
4. `LightController` sends pan if the current state is valid for output.
5. `TkApp` renders the image and overlays using `FrameState` and `TargetState`.

The GUI must not calculate tracking geometry directly. It may only:

- switch modes
- provide click coordinates
- render the latest state

## Mode Behavior

### Auto mode

- Continue tracking as the current prototype does.
- Use the automatic target person when a valid scene center exists.
- Show:
  - working area
  - TV markers
  - scene center
  - automatic target
  - line from scene center to target
  - current pan values and FPS

### Calibrate mode

- Continue scene analysis so the scene center stays current.
- Ignore the automatic target for pan output.
- Accept clicks inside the working scene area.
- Use the clicked X position as the manual target.
- Show:
  - scene center
  - click marker
  - vertical guide through the clicked point
  - line from scene center to click point
  - relative scene position, for example `scene x: -0.32`
  - pan value derived from the click

If no valid scene center exists, the app should block calibration clicks and show a clear status such as `Scene center not available`.

## Coordinate Handling

Coordinate transforms are critical and should be explicit:

1. camera frame coordinates
2. ROI coordinates
3. working ROI coordinates
4. canvas coordinates in `tkinter`

The app should store manual clicks in working ROI coordinates, because that matches the scene geometry and targeting math. The GUI will therefore need a reliable conversion from canvas click coordinates back into working ROI coordinates.

## Pan Mapping

The current prototype uses:

- center pan: `88.5`
- horizontal scale: `37.0`
- EMA smoothing with alpha `0.2`

The calibration mode should reuse the same mapping so manual aiming is directly comparable to automatic aiming:

```text
scene_offset_norm = (target_x - scene_center_x) / (working_roi_width / 2)
scene_offset_norm = clamp(scene_offset_norm, -1.0, 1.0)
pan_raw = center_pan + scene_offset_norm * pan_scale
pan_smoothed = ema(pan_raw)
```

This keeps calibration meaningful because the operator sees the same pan behavior that auto mode uses.

## Error Handling

### Camera failures

- If the camera cannot be opened, the app should fail fast with a visible error.
- If frame reads fail after startup, the app should show an error state and stop the update loop cleanly.

### Missing scene geometry

- If fewer than two TV detections are available, `scene_center` is unavailable.
- In this case:
  - `Auto` should avoid sending a fresh pan command based on invalid geometry.
  - `Calibrate` should reject clicks and explain why.

### OSC failures

- OSC send errors should not crash the UI.
- The app should surface a warning state in the status area.

## Testing Strategy

Unit tests should focus on pure functions:

- click coordinate conversion into working ROI coordinates
- normalized scene offset computation
- pan mapping from normalized offset
- clamping and smoothing behavior

Manual verification should cover:

1. app launches and camera feed appears
2. mode switch updates the active targeting logic
3. auto mode still moves pan from detected subject position
4. calibrate mode ignores auto target and uses click X instead
5. click marker and `scene x` label match expected left / center / right behavior
6. missing scene center blocks calibration clearly

## Implementation Notes

- Preserve the existing ROI definition unless testing shows it should change.
- Keep YOLO model loading and tracker setup outside the Tk render path so startup is heavier, not every frame.
- Avoid threading first if Tk `after(...)` scheduling is sufficient; only add worker threads if the UI becomes unresponsive.
- Keep hardware-dependent details in `light_controller.py` so future dry-run or mock controllers are easy to add.

## Open Questions Resolved

- The app should be built with `tkinter`.
- It needs a mode switch between `Auto` and `Calibrate`.
- Calibration is horizontal only and is intended for pan calibration.
- It does not need screenshot saving.
- Calibration UI must show the clicked point and its relative position inside the scene.

## Next Step

Create an implementation plan that refactors the prototype into the modular structure above before coding the new GUI behavior.
