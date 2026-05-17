import numpy as np
type CalibrationPoint = tuple[float, float, float, float]
from scipy.interpolate import RBFInterpolator
# (x, y, pan, tilt)
CALIBRATION_POINTS: tuple[CalibrationPoint, ...] = (
    (-5.15, 1.5, 62, 48),
    (4.61, 1.5, 110, 48),
    (2.06, 1.05, 98, 51),
    (0.04, 1.79, 88, 44),
    (-2.72, 1.23, 74, 48),
    (-5.62, 2.28, 60.3, 41),
    (-7.42, 2.04, 53.3, 45),
    (-2.89, 1.6, 73, 46),
    (-0.9, 1.13, 83, 49),
    (1.4, 1.29, 95, 48),
    (2.9, 1.65, 103, 45),
    (-4.2, 1, 68.8, 51.5),
    (-3.61, 1.56, 69.8, 46.0),
    (-0.59, 1.75, 85, 44),
    (-4.2, 2.23, 66, 41),
    (4.11, 2.05, 109, 43),
    (7.25, 1.96, 122, 47),
    (-1.23, 0.73, 82, 54),
    (1.36, 0.78, 94, 54),
    (-2.32, 1.13, 76, 49),
    (-5, 1.37, 63, 48),
    (-3.15, 1.18, 72.5, 49),
    (2.21, 1.32, 99, 47.2),
    (-2.89, 2.13, 72, 41),
    (-0.11, 2.28, 87, 39),
    (2.73, 2.15, 102.4, 41),
    (0.04, 0.33, 88, 54)
)

X = np.array([[p[0], p[1]] for p in CALIBRATION_POINTS])
pan_values = np.array([p[2] for p in CALIBRATION_POINTS])
tilt_values = np.array([p[3] for p in CALIBRATION_POINTS])

_pan_interpolator = RBFInterpolator(
    X,
    pan_values,
    kernel='thin_plate_spline',
    smoothing=0.05
)
_tilt_interpolator = RBFInterpolator(
    X,
    tilt_values,
    kernel='thin_plate_spline',
    smoothing=0.05
)

def translate_point_to_pan_tilt(x: float, y: float) -> tuple[float, float]:
    point = np.array([[x, y]])
    pan = float(_pan_interpolator(point)[0])
    tilt = float(_tilt_interpolator(point)[0])
    return pan, tilt