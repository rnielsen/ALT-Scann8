"""Camera-based registration for Regular 8 film in the ALT-Scann8 gate."""

import os
from pathlib import Path

import cv2
import numpy as np


# Interior of the perforation lane in this camera's horizontally flipped image.
LANE_LEFT = 0.05
LANE_RIGHT = 0.21


AUTO_FORWARD_LOG = "R8-auto-forward.log"


def record_auto_forward(folder, frame, offset=None, pitch=None):
    """Log each frame length entered during a forward search."""
    with (Path(folder) / AUTO_FORWARD_LOG).open("a+b") as events:
        if os.name == "posix":
            import fcntl
            fcntl.flock(events, fcntl.LOCK_EX)
        if events.seek(0, os.SEEK_END):
            events.seek(-1, os.SEEK_END)
            if events.read(1) != b"\n":
                events.write(b"\n")
        detail = "lost lock" if offset is None else f"offset {offset:+d} px, pitch {pitch:.1f} px"
        events.write(f"Possible skip before output frame {frame}, {detail}\n".encode())
        events.flush()
        os.fsync(events.fileno())


def _outlined_r8_holes(image, holes):
    """Verify complete bright runs against closed perforation outlines in the gate."""
    height, width = image.shape[:2]
    tolerance = max(2, 0.012 * height)
    full = [(a, b) for a, b in holes if a > tolerance and b < height - tolerance]
    if not full:
        return False
    scale = min(1.0, 400 / height)
    gate = image[:, :round(width * 0.30)]
    if round(gate.shape[1] * scale) < 3:
        return False
    if gate.dtype != np.uint8:
        gate = np.clip(gate, 0, 255).astype(np.uint8)
    gate = cv2.resize(gate, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if gate.ndim == 3:
        gate = cv2.cvtColor(gate[:, :, :3], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gate, (3, 3), 0), 15, 45)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    outlines = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (0 < x < width * scale * LANE_LEFT and 0.18 * width * scale <= w <= 0.29 * width * scale
                and y > 0 and y + h < gate.shape[0] and cv2.contourArea(contour) >= 0.87 * w * h):
            outlines.append((y / scale, (y + h) / scale))
    return all(any(abs(top - a) <= tolerance and abs(bottom - b) <= tolerance
                   for top, bottom in outlines) for a, b in full)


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
    if high - low < 12:
        return None
    low_contrast = high - low < 45
    level = 0.50 if low_contrast else 0.80
    bright = (lane > low + level * (high - low)).mean(axis=1) >= 0.75
    edges = np.flatnonzero(np.diff(bright, prepend=False, append=False))
    holes = [(a, b) for a, b in edges.reshape(-1, 2)
             if b - a >= height * (0.025 if a == 0 or b == height else 0.13)]
    if low_contrast and not _outlined_r8_holes(image, holes):
        return None
    measurement = _r8_position_from_holes(holes, height, target_y)
    if measurement is not None or low_contrast:
        return measurement

    # Edge printing or a bright patch of sky can cross the sampled columns.
    # Recheck the full width of each candidate only when the strip is ambiguous.
    scale = min(1.0, 400 / height)
    gate = image[:, :round(width * 0.30)]
    if round(gate.shape[1] * scale) < 3:
        return None
    gate = cv2.resize(gate, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if gate.ndim == 3:
        gate = gate[:, :, :3].min(axis=2)
    # Bright sky can merge with a hole at the first cutoff. The brightest
    # pixels can also fragment an unevenly lit hole. Try an intermediate
    # cutoff if neither mask yields valid perforation geometry.
    for cutoff in (level, 0.95, 0.90):
        mask = (gate > low + cutoff * (high - low)).astype(np.uint8)
        measurement = _r8_position_from_mask(mask, image, scale, target_y)
        if measurement is not None:
            return measurement
    return None


def _r8_position_from_mask(mask, image, scale, target_y):
    height, width = image.shape[:2]
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    holes = []
    slivers = []
    obscured = []
    full_box = None
    for x, y, w, h, area in components[1:]:
        if not (0 < x < width * scale * LANE_LEFT and 0.18 * width * scale <= w <= 0.29 * width * scale
                and x + w < mask.shape[1]):
            continue
        clipped = y == 0 or y + h == mask.shape[0]
        top = round(y / scale)
        bottom = height if y + h == mask.shape[0] else round((y + h) / scale)
        if clipped and 2 <= h < 0.025 * height * scale and area >= 0.75 * w * h:
            # A rounded end cut by the image border fills less of its bounding box.
            slivers.append((top, bottom, x, w))
        elif (area >= 0.89 * w * h
              and (0.025 if clipped else 0.17) * height * scale <= h <= 0.30 * height * scale):
            holes.append((top, bottom))
            if not clipped:
                full_box = x, w
        elif not clipped and 0.17 * height <= bottom - top <= 0.30 * height and area >= 0.75 * w * h:
            obscured.append((top + bottom) / 2)
    if full_box is None:
        # At a splice the only clean hole can be clipped by the gate. Its
        # inner edge is about one sixth of a pitch from its frame line.
        if len(holes) != 1 or len(obscured) != 1:
            return None
        top, bottom = holes[0]
        inner_edge = bottom if top == 0 else top
        pitch = abs(inner_edge - obscured[0]) * 6 / 5
        if not 0.17 * height <= pitch / 3 <= 0.30 * height:
            return None
        bounds = r8_picture_bounds(image, pitch)
        if bounds is None:
            return None
        near, far = bounds if top == 0 else bounds[::-1]
        pitch = abs(far - near)
        if (not top <= near <= bottom or abs(abs(near - inner_edge) - pitch / 6) > 0.03 * pitch
                or abs(far - obscured[0]) > 0.05 * pitch):
            return None
        return round((near + far) / 2 - target_y), float(pitch)
    if len(holes) == 1 and slivers:
        a, b = holes[0]
        full_x, full_w = full_box
        nominal_pitch = 3 * (b - a)
        for top, bottom, x, w in slivers:
            # Compare corresponding edges: two bottom edges for a top sliver,
            # or two top edges for a bottom sliver.
            spacing = b - bottom if top == 0 else top - a
            if (0.80 * full_w <= w <= 1.05 * full_w
                    and abs((x + w / 2) - (full_x + full_w / 2)) <= 0.04 * full_w
                    and abs(spacing - nominal_pitch) <= 0.08 * nominal_pitch):
                holes.append((top, bottom))
    holes.sort()
    if len(holes) == 1:
        a, b = holes[0]
        pitch = 3 * (b - a)
        # If a neighbor should be visible, it may be obscured. Require two
        # picture boundaries one pitch apart, one lined up with the intact hole.
        if b - pitch > 0.03 * height or a + pitch < 0.97 * height:
            bounds = r8_picture_bounds(image, pitch)
            if bounds is None or min(abs(line - (a + b) / 2) for line in bounds) > 0.03 * pitch:
                return None
            top, bottom = bounds
            return round((top + bottom) / 2 - target_y), float(bottom - top)
    return _r8_position_from_holes(holes, height, target_y)


def _r8_position_from_holes(holes, height, target_y):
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


def r8_picture_bounds(image, pitch, *, require_overlap=False):
    """Find two complete dark frame lines in the picture area, one film pitch apart."""
    height, width = image.shape[:2]
    # Stay inside the picture, away from the perforations and gate edges.
    columns = image[:, int(width * 0.36):int(width * 0.90):max(1, width // 120)]
    if columns.size == 0:
        return None
    if columns.ndim == 3:
        columns = columns[:, :, :3].mean(axis=2)
    profile = np.percentile(columns, 85, axis=1)
    # At a splice, dark scene content on one side can obscure a boundary.
    # Candidates from the darker core need independent overlap confirmation.
    dark = profile < (12 if require_overlap else 32)
    edges = np.flatnonzero(np.diff(dark, prepend=False, append=False))
    lines = []
    flank = max(2, round(pitch * 0.016))
    for a, b in edges.reshape(-1, 2):
        if not 0.006 * pitch <= b - a <= 0.065 * pitch or a < flank or b + flank > height:
            continue
        # Require picture content on both sides, not just a black bar at the gate.
        background = min(np.median(columns[a-flank:a]), np.median(columns[b:b+flank]))
        if background - np.median(columns[a:b]) > (6 if require_overlap else 20):
            lines.append((a + b) / 2)
    pairs = [(top, bottom) for top in lines for bottom in lines
             if top < height / 2 < bottom and abs(bottom - top - pitch) < 0.05 * pitch]
    return pairs[0] if len(pairs) == 1 else None


def r8_full_travel(previous, current, expected_shift, pitch):
    """Distinguish a one-frame advance from a stationary view of a repeated scene."""
    if previous is None or previous.shape != current.shape or not 0.75 * pitch <= expected_shift <= 1.25 * pitch:
        return False
    h, w = current.shape[:2]
    radius = max(3, round(0.038 * pitch))
    side = max(2, round(0.009 * w))
    rows, cols = max(8, round(0.065 * pitch)), max(10, round(0.072 * w))
    shift = round(expected_shift)
    overlap = h - shift - radius - rows - 1
    if overlap <= radius:
        return False

    def detail(im):
        if im.ndim == 3:
            im = cv2.cvtColor(im[:, :, :3], cv2.COLOR_RGB2GRAY)
        im = im.astype(np.float32)
        return im - cv2.GaussianBlur(im, (0, 0), max(1, pitch / 266))

    old, new = detail(previous), detail(current)
    votes = []
    first = max(1, round(0.014 * pitch))
    bands = min(5, 1 + (overlap - first) // rows)
    if bands < 2:
        return False
    for y in np.linspace(first, overlap, bands, dtype=int):
        for fraction in (0.33, 0.45, 0.58, 0.73, 0.83):
            x = round(w * fraction)
            template = new[y:y+rows, x:x+cols]
            if template.std() < 2.5:
                continue
            matches = []
            for guess in (0, shift):
                top = max(0, y + guess - radius)
                region = old[top:y+guess+radius+rows, x-side:x+cols+side]
                _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))
                matches.append((score, top + dy - y, dx - side))
            still, moved = matches
            if still[0] > 0.8 and still[0] - moved[0] > 0.10:
                return False
            if moved[0] > 0.8 and moved[0] - still[0] > 0.10:
                votes.append((moved[1], moved[2], x, y))
    # Several patches, at different rows and columns, must agree on translation.
    tol = max(1, round(0.003 * pitch))
    for dy, dx, _, _ in votes:
        agree = [v for v in votes if abs(v[0] - dy) <= tol and abs(v[1] - dx) <= tol]
        if (len(agree) >= max(3, 0.8 * len(votes)) and len({v[2] for v in agree}) >= 2
                and len({v[3] for v in agree}) >= 2):
            return True
    return False


def r8_short_travel(previous, current, expected_shift, pitch):
    """Distinguish a partial advance from a move one pitch longer using shared film detail."""
    if previous is None or not 0 < expected_shift < 0.7 * pitch:
        return None
    old = np.asarray(previous)
    new = np.asarray(current)
    if old.shape != new.shape:
        return None
    height, width = new.shape[:2]
    shifts = (round(expected_shift), round(expected_shift + pitch))
    radius = max(3, round(0.018 * pitch))
    # Compare identical pixels of the new image under BOTH hypotheses. If the
    # longer move leaves too little overlap, we cannot rule out a real overshoot.
    y = radius
    rows = min(round(0.12 * pitch), height - shifts[1] - y - radius)
    if rows < max(8, round(0.025 * pitch)):
        return None

    def detail(patch):
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2GRAY)
        patch = patch.astype(np.float32)
        return patch - cv2.GaussianBlur(patch, (0, 0), max(1, pitch / 350))

    def detail_template(image, y, rows, x, end):
        # Filter with real neighboring pixels on every side. Blurring a cropped
        # template reflects its border and can invent edges absent in the search image.
        pad = min(radius, y, x, image.shape[0] - y - rows, image.shape[1] - end)
        patch = image[y-pad:y+rows+pad, x-pad:end+pad]
        return detail(patch)[pad:pad+rows, pad:pad+end-x]

    def match(template, y, x, shift):
        rows, cols = template.shape
        top = y + shift - radius
        region = detail(old[top:top+rows+2*radius, x-radius:x+cols+radius])
        result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(result)
        return score, (dx - radius, shift + dy - radius)

    bands = [(round(a * width), round(b * width)) for a, b in ((0.03, 0.18), (0.35, 0.91))]
    matches = []
    # The upper strip is visible under both hypotheses. Blank sky or a blank
    # part of the perforation lane may abstain; conflicting evidence cannot.
    for x, end in bands:
        if x <= radius or end + radius > width:
            return None
        template = detail_template(new, y, rows, x, end)
        if template.std() < 1:
            continue
        short_score, motion = match(template, y, x, shifts[0])
        long_score, _ = match(template, y, x, shifts[1])
        if long_score >= 0.65 and short_score - long_score < 0.10:
            return None
        if short_score >= 0.65 and short_score - long_score >= 0.10:
            matches.append(motion)
    if not matches:
        return None

    # A short move leaves a much larger overlap. Select the most textured of
    # three strips independently in the film edge and in the picture. Both
    # must reproduce the translation measured above, including sideways drift.
    overlap = height - shifts[0] - 2 * radius
    rows = min(round(0.16 * pitch), overlap // 4)
    if rows < 8:
        return None
    for x, end in bands:
        candidates = []
        for fraction in (0.20, 0.48, 0.76):
            y = radius + round((overlap - rows) * fraction)
            template = detail_template(new, y, rows, x, end)
            candidates.append((template.std(), y, template))
        contrast, y, template = max(candidates, key=lambda entry: entry[0])
        if contrast < 1:
            return None
        score, motion = match(template, y, x, shifts[0])
        if score < 0.80:
            return None
        matches.append(motion)
    if any(max(axis) - min(axis) > max(3, pitch * 0.004) for axis in zip(*matches)):
        return None
    return round(float(np.median([dy for _, dy in matches])))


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


def r8_motion_view(image):
    """Small grayscale copy retaining both picture and sprocket detail."""
    height, width = image.shape[:2]
    stride = max(1, min(height // 288, width // 384))
    view = cv2.resize(image[::stride, ::stride], (128, 96), interpolation=cv2.INTER_AREA)
    if view.ndim == 3:
        view = cv2.cvtColor(view[:, :, :3], cv2.COLOR_RGB2GRAY)
    return view.astype(np.float32)


def r8_view_changed(before, after):
    # Subtract the overall exposure shift and compensate for modest gain changes.
    # Test the lane separately so repeated scenes can still show partial travel.
    for columns in (slice(6, 27), slice(42, 118)):
        old, new = before[3:-3, columns], after[3:-3, columns]
        gain = np.clip(new.std() / max(1, old.std()), 0.75, 1.33)
        delta = new - gain * old
        if np.mean(np.abs(delta - np.median(delta)) > 9) > 0.035:
            return True
    return False


class R8Advance:
    """Estimate motor steps per perforation from travel between accepted photos."""

    def __init__(self, initial_steps, check_mid_advance=False):
        self.check_mid_advance = check_mid_advance
        self.target_before_move = None
        self.commanded_fraction = 0
        self.initial_steps = initial_steps
        self.steps_per_pitch = initial_steps
        self.previous_phase = None
        self.last_pitch = None
        self.recent_pitches = []
        self.reference_pitch = None
        self.fit_rechecked = False
        self.last_advance = 0
        self.recent = []
        self.photos = 0
        self.search_steps = 0
        self.before_feed = None
        self.feed_fraction = 0
        self.motion_rechecked = False
        self.moved_since_save = False
        self.feed_retried = False

    def watch_feed(self, view, steps, *, retry=False):
        self.feed_fraction = steps / self.steps_per_pitch
        self.before_feed = view if retry or self.feed_fraction >= 0.12 else None
        self.motion_rechecked = False
        if retry:
            self.feed_retried = True
            self.previous_phase = None  # A slipping move cannot calibrate steps per pitch.
            if self.target_before_move is not None:
                self.commanded_fraction = self.feed_fraction

    def feed_status(self, view):
        if self.before_feed is None:
            return None
        if r8_view_changed(self.before_feed, view):
            self.before_feed = None
            self.moved_since_save = True
            return None
        if not self.motion_rechecked:
            self.motion_rechecked = True
            return "recheck"
        # Similar successive pictures can look identical after a whole pitch.
        # A fractional probe moves even their sprocket holes to a new position.
        if self.search_steps == 0 and self.feed_fraction >= 0.8:
            return "probe"
        return "stalled"

    def feed_retry_steps(self):
        """Retry one interrupted advance only after observed travel toward this frame."""
        if not self.moved_since_save or self.feed_retried:
            return 0
        steps = round(min(0.25, self.feed_fraction) * self.steps_per_pitch)
        if self.search_steps:
            steps = min(steps, 3 * round(self.steps_per_pitch) - self.search_steps)
        return max(0, steps)

    def search_move(self, measurement, height):
        """Choose a forward probe within the remaining three-pitch step budget."""
        fraction = 0.45
        if measurement:
            offset, pitch = measurement
            if 0 < pitch < height / 1.04:
                phase = (offset / pitch) % 1
                if phase > 0.12:
                    fraction = min(fraction, phase)
        remaining = 3 * round(self.steps_per_pitch) - self.search_steps
        return min(400, remaining, max(1, round(fraction * self.steps_per_pitch)))

    def bounded_move(self, target, requested_steps):
        """Remember distance to the wanted center before issuing a sub-frame move."""
        # A dragging reel can inflate the learned step count. Keep the check
        # close to half a pitch even if the capstan suddenly regains traction.
        limit = min(0.52 * self.steps_per_pitch, 0.65 * self.initial_steps)
        steps = max(1, min(400, round(limit), round(requested_steps)))
        self.target_before_move = target
        self.commanded_fraction = steps / self.steps_per_pitch
        return steps

    def tracked_offset(self, offset, pitch):
        """Resolve the periodic measurement against the last bounded forward move."""
        phase = offset / pitch
        before = self.target_before_move
        # Equivalent centers are one pitch apart. Allow a little settling in
        # either direction, but accept at most one physically plausible center.
        remaining = phase + np.floor(before + 0.035 - phase)
        travel = before - remaining
        if travel > min(0.82, 1.5 * self.commanded_fraction + 0.06):
            return None
        return round(remaining * pitch)

    def next_advance(self, offset, pitch, corrections):
        self.moved_since_save = False
        self.feed_retried = False
        phase = offset / pitch  # Positive when the film still needs to advance.
        if self.previous_phase is not None:
            travel = 1 + self.previous_phase - phase
            steps = self.last_advance + sum(count for _, count in corrections)
            if 0.5 <= travel <= 1.5:
                estimate = steps / travel
                if 0.7 * self.steps_per_pitch <= estimate <= 1.4 * self.steps_per_pitch:
                    self.recent = (self.recent + [estimate])[-5:]
                    self.steps_per_pitch = float(np.median(self.recent))
        # Once calibrated, aim 2% of a pitch short. Any remaining forward
        # correction is possible, whereas the transport cannot undo overshoot.
        target_phase = 0.02 if self.previous_phase is not None else 0
        self.previous_phase = phase
        self.last_pitch = pitch
        self.recent_pitches = (self.recent_pitches + [pitch])[-5:]
        self.reference_pitch = float(np.median(self.recent_pitches))
        self.fit_rechecked = False
        # Nano accepts 1..400 steps per advance command.
        requested = self.steps_per_pitch * (1 + phase - target_phase)
        if self.check_mid_advance:
            self.last_advance = self.bounded_move(1 + phase, requested)
        else:
            self.target_before_move = None
            self.last_advance = max(1, min(400, round(requested)))
        return self.last_advance
