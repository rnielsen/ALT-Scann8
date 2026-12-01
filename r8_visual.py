"""Camera-based registration for Regular 8 film in the ALT-Scann8 gate."""

import numpy as np


# Interior of the perforation lane in this camera's horizontally flipped image.
LANE_LEFT = 0.05
LANE_RIGHT = 0.21


def measure_r8_frame(image, target_y):
    """Return (signed frame-center offset, perforation pitch) in pixels, or None."""
    image = np.asarray(image)
    height, width = image.shape[:2]
    left, right = round(width * LANE_LEFT), round(width * LANE_RIGHT)
    if right <= left:
        return None
    lane = image[:, left:right:max(1, (right - left) // 32)]
    # Holes transmit the backlight across the lane. Edge lettering and isolated
    # highlights rarely illuminate three quarters of its width in every channel.
    if lane.ndim == 3:
        lane = lane[:, :, :3].min(axis=2)
    low, high = np.percentile(lane, (10, 90))
    if high - low < 45:
        return None
    bright = (lane > low + 0.80 * (high - low)).mean(axis=1) >= 0.75
    edges = np.flatnonzero(np.diff(bright, prepend=False, append=False))
    holes = [(a, b) for a, b in edges.reshape(-1, 2)
             if b - a >= height * (0.025 if a == 0 or b == height else 0.13)]
    full = [b - a for a, b in holes if a > 0 and b < height]
    if not holes or any(b - a > 0.34 * height for a, b in holes):
        return None

    # On this gate a full R8 perforation occupies about one third of a pitch.
    # Use the actual gap between inner edges whenever both holes are visible.
    if len(holes) == 2:
        gap = holes[1][0] - holes[0][1]
        hole_height = np.mean(full) if full else gap / 2
        if not 0.32 * height <= gap <= 0.66 * height or not 1.6 <= gap / hole_height <= 2.5:
            return None
        pitch = gap + hole_height
        center = (holes[0][1] + holes[1][0]) / 2
    elif len(holes) == 1 and full:
        pitch = 3 * full[0]
        hole_y = sum(holes[0]) / 2
        center = min((hole_y + pitch / 2, hole_y - pitch / 2),
                     key=lambda y: abs(y - target_y))
    else:
        return None
    return round(center - target_y), float(pitch)


def r8_correction_stop_reason(history, offset, pixels_per_step):
    """After ten moves, continue only while recent measurements show net progress."""
    if len(history) < 10:
        return None
    if len(history) >= 20:
        return "Reached the limit of 20 corrections."
    # Compare against the best earlier offset as well as the recent trend.
    # Oscillation between two positions must not count as forward progress.
    earlier_best = min(previous for previous, _ in history[:-3])
    if earlier_best - offset < max(2, pixels_per_step / 2):
        return "The film is no longer making measurable progress toward the target."
    return None
