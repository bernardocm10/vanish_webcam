"""One class per effect: when it triggers, how it animates, what stays on screen.

The video loop in app.py only handles the camera, the background and the
keys. A mode declares what it needs (models, recognizer, sound), receives
detection results (computed off the video thread) and draws each frame. To add
an effect, subclass Mode and register it in MODES.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np

from . import detectors
from .detectors import (
    GokuPoseDetector, HandsUpPoseDetector, SalutePoseDetector, create_chest_hands_detector, create_gesture_recognizer,
    create_hand_landmarker, create_pose_detector,
)

from .effects.ash import (
    EFFECT_SECONDS as ASH_EFFECT_SECONDS, HANDS_UP_HOLD_SECONDS, make_ash, render_ash, render_remains,
)
from .effects.goku import (
    EFFECT_SECONDS as GOKU_EFFECT_SECONDS, HOLD_SECONDS as GOKU_HOLD_SECONDS, SOUND_NAME as GOKU_SOUND_NAME,
    HoldTracker, make_speed_lines,
    render_teleport, sound_path, teleport_region,
)
from .effects.itachi import (
    EFFECT_SECONDS as ITACHI_EFFECT_SECONDS, HOLD_SECONDS as ITACHI_HOLD_SECONDS, BloodTint, CrowFlock, make_flock,
    render_flock,
)
from .effects.naruto import (
    EFFECT_SECONDS as NARUTO_EFFECT_SECONDS, HOLD_SECONDS as NARUTO_HOLD_SECONDS,
    landed_log_anchor, load_log,
    overlay_log, render_substitution, substitution_anchor,
)
from .effects.normal import VANISH_SECONDS, apply_dissolve, make_dissolve_fields
from .effects.particles import (
    EFFECT_SECONDS as PARTICLES_EFFECT_SECONDS, SALUTE_HOLD_SECONDS, ParticleCloud, make_particles,
    render_particles,
)
from .i18n import t
from .models import FACE_MODEL, GESTURE_MODEL, HAND_MODEL
from .paths import ASSETS_DIR
from .sound import SOUND_PATH

# BGR frame, timestamp in ms -> person mask (0..1) at full resolution.
Segment = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class FrameInfo:
    frame: np.ndarray
    background: np.ndarray
    now: float
    timestamp_ms: int


class Mode:
    """Phases: ready -> vanishing -> vanished (-> appearing -> ready, Goku and Itachi only)."""

    name = ""
    # MediaPipe models the detector needs, besides the segmenter.
    models: tuple[Path, ...] = ()
    detect_interval = 0.14
    # V and R work from the keyboard; Goku turns them off: only the gesture counts.
    manual_keys = True
    detect_while_vanished = False

    @staticmethod
    def create_recognizer():
        """The recognizer this effect detects with, run off the video thread."""
        raise NotImplementedError

    @staticmethod
    def detect(recognizer, image: mp.Image, timestamp_ms: int):
        """One detection on the recognizer thread; the result goes to on_detection."""
        raise NotImplementedError

    @staticmethod
    def sound_file() -> Path | None:
        """Played when vanishing; None: silent."""
        return None

    # A missing optional sound leaves the effect silent instead of stopping it.
    sound_optional = False

    def __init__(self, segment: Segment, sound=None):
        self.segment = segment
        self.sound = sound
        self.phase = "ready"
        self.started: float | None = None

    @property
    def title(self) -> str:
        return t(f"mode.{self.name}.title")

    @property
    def instructions(self) -> str:
        return t(f"mode.{self.name}.instructions")

    @property
    def detecting(self) -> bool:
        return self.phase == "ready" or (self.detect_while_vanished and self.phase == "vanished")

    def detection_image(self, frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def on_detection(self, result, now: float) -> None:
        raise NotImplementedError

    def vanish(self, now: float) -> None:
        self.phase = "vanishing"
        self.started = now
        if self.sound is not None:
            self.sound.play()

    def reappear(self) -> None:
        self.phase = "ready"
        self.started = None

    def reset(self) -> None:
        """New background: back to the visible person."""
        self.reappear()

    def background_changed(self) -> None:
        """The background was refreshed; drop anything drawn on top of the old one."""

    def configure(self, settings) -> None:
        """Take the preferences this effect uses (user_data.Settings); most use none."""

    def render(self, info: FrameInfo) -> np.ndarray:
        raise NotImplementedError


# The V must be seen for a moment: a single frame is often a hand passing by.
V_SIGN_HOLD_SECONDS = 0.3


class VSignMode(Mode):
    """Effects triggered by index and middle fingers apart in a V."""

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        self.hold = HoldTracker(hold_seconds=V_SIGN_HOLD_SECONDS)

    def on_detection(self, result, now: float) -> None:
        name, score = result
        # After R the hand must come down before vanishing again.
        if self.hold.update(name == "Victory" and score >= 0.62, now) and self.phase == "ready":
            self.vanish(now)


class NormalMode(VSignMode):
    name = "normal"
    models = (GESTURE_MODEL,)
    create_recognizer = staticmethod(create_gesture_recognizer)

    @staticmethod
    def detect(recognizer, image: mp.Image, timestamp_ms: int):
        # Looked up on every call (not bound here) so the tests can replace it.
        return detectors.recognize_gesture(recognizer, image, timestamp_ms)

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        self.fields: tuple[np.ndarray, np.ndarray] | None = None
        self.mask: np.ndarray | None = None
        self.mask_at = float("-inf")

    def reappear(self) -> None:
        super().reappear()
        self.mask = None
        self.mask_at = float("-inf")

    def render(self, info: FrameInfo) -> np.ndarray:
        if self.phase == "ready":
            return info.frame
        if self.phase == "vanished":
            return info.background
        height, width = info.frame.shape[:2]
        if self.fields is None or self.fields[0].shape != (height, width):
            self.fields = make_dissolve_fields(height, width)
        # The silhouette updates at 20 Hz during the dissolve.
        if self.mask is None or info.now - self.mask_at >= 0.05:
            self.mask = self.segment(info.frame, info.timestamp_ms)
            self.mask_at = info.now
        progress = min(1.0, (info.now - self.started) / VANISH_SECONDS)
        if progress >= 1.0:
            self.phase = "vanished"
            return info.background
        return apply_dissolve(info.frame, info.background, self.mask, progress, *self.fields)


def half_resolution_rgb(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    # Face and hands do not need 720p: half resolution is enough.
    if width > 800:
        frame = cv2.resize(frame, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class ParticlesMode(Mode):
    name = "particles"
    models = (HAND_MODEL, FACE_MODEL)
    pose_detector: type[GokuPoseDetector] = SalutePoseDetector

    @classmethod
    def create_recognizer(cls):
        return create_pose_detector(cls.pose_detector)

    @staticmethod
    def detect(recognizer, image: mp.Image, timestamp_ms: int):
        return recognizer.recognize_pose(image, timestamp_ms)
    detect_interval = 0.066

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        self.cloud: ParticleCloud | None = None
        self.hold = HoldTracker(hold_seconds=SALUTE_HOLD_SECONDS)

    def detection_image(self, frame: np.ndarray) -> np.ndarray:
        return half_resolution_rgb(frame)

    def on_detection(self, saluting, now: float) -> None:
        # After R the hand must come down before vanishing again.
        if self.hold.update(bool(saluting), now) and self.phase == "ready":
            self.vanish(now)

    def vanish(self, now: float) -> None:
        super().vanish(now)
        self.cloud = None

    def reappear(self) -> None:
        super().reappear()
        self.cloud = None

    def render(self, info: FrameInfo) -> np.ndarray:
        if self.phase == "ready":
            return info.frame
        if self.phase == "vanished":
            return info.background
        # Silhouette captured once: no segmentation while the fragments fly.
        if self.cloud is None:
            self.cloud = make_particles(info.frame, self.segment(info.frame, info.timestamp_ms))
        elapsed = info.now - self.started
        if elapsed >= PARTICLES_EFFECT_SECONDS:
            self.phase = "vanished"
            self.cloud = None
            return info.background
        return render_particles(info.background, self.cloud, elapsed)


class AshMode(ParticlesMode):
    """Hands up: the silhouette turns to ash, crumbles, and the pile stays until R."""

    name = "ash"
    pose_detector = HandsUpPoseDetector

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        # After R the hands must come down before vanishing again (inherited on_detection).
        self.hold = HoldTracker(hold_seconds=HANDS_UP_HOLD_SECONDS)
        self.vanished_frame: np.ndarray | None = None

    def vanish(self, now: float) -> None:
        super().vanish(now)
        self.vanished_frame = None

    def reappear(self) -> None:
        super().reappear()
        self.vanished_frame = None

    def background_changed(self) -> None:
        self.vanished_frame = None

    def render(self, info: FrameInfo) -> np.ndarray:
        if self.phase == "ready":
            return info.frame
        if self.phase == "vanished":
            if self.vanished_frame is None:
                self.vanished_frame = (info.background if self.cloud is None
                                       else render_remains(info.background, self.cloud))
            return self.vanished_frame
        # Silhouette captured once: the statue does not follow the person.
        if self.cloud is None:
            self.cloud = make_ash(info.frame, self.segment(info.frame, info.timestamp_ms))
        elapsed = info.now - self.started
        if elapsed >= ASH_EFFECT_SECONDS:
            self.phase = "vanished"
            self.vanished_frame = render_remains(info.background, self.cloud)
            return self.vanished_frame
        return render_ash(info.background, self.cloud, elapsed)


class NarutoMode(Mode):
    name = "naruto"
    models = (HAND_MODEL,)
    create_recognizer = staticmethod(create_hand_landmarker)
    sound_file = staticmethod(lambda: SOUND_PATH)

    @staticmethod
    def detect(recognizer, image: mp.Image, timestamp_ms: int):
        return recognizer.recognize_joined_hands(image, timestamp_ms)
    detect_interval = 0.08

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        self.log_sprite = load_log()
        self.log_cache: dict[int, np.ndarray] = {}
        self.mask: np.ndarray | None = None
        self.anchor: tuple[int, int, int] | None = None
        self.vanished_frame: np.ndarray | None = None
        self.hold = HoldTracker(hold_seconds=NARUTO_HOLD_SECONDS, grace_seconds=0.2)

    def on_detection(self, joined, now: float) -> None:
        # After R the hands must separate before vanishing again.
        if self.hold.update(bool(joined), now) and self.phase == "ready":
            self.vanish(now)

    def vanish(self, now: float) -> None:
        super().vanish(now)
        self.anchor = None
        self.vanished_frame = None

    def reappear(self) -> None:
        super().reappear()
        self.mask = None
        self.anchor = None
        self.vanished_frame = None

    def background_changed(self) -> None:
        self.vanished_frame = None

    def render(self, info: FrameInfo) -> np.ndarray:
        if self.phase == "ready":
            return info.frame
        if self.phase == "vanished":
            if self.vanished_frame is None:
                self.vanished_frame = info.background.copy()
                if self.anchor is not None:
                    landed = landed_log_anchor(self.anchor, info.frame.shape[0])
                    overlay_log(self.vanished_frame, self.log_sprite, landed, cache=self.log_cache)
            return self.vanished_frame
        age = max(0.04, info.now - self.started)
        # The silhouette is needed only while the person is still visible.
        if self.anchor is None or age < 0.13:
            self.mask = self.segment(info.frame, info.timestamp_ms)
            if self.anchor is None:
                self.anchor = substitution_anchor(self.mask)
        display = render_substitution(
            info.frame, info.background, self.mask, self.log_sprite, self.anchor, age, self.log_cache
        )
        if age >= NARUTO_EFFECT_SECONDS:
            self.phase = "vanished"
            self.vanished_frame = display
        return display


class GokuMode(Mode):
    name = "goku"
    models = (HAND_MODEL, FACE_MODEL)
    pose_detector: type[GokuPoseDetector] = GokuPoseDetector
    sound_optional = True

    @staticmethod
    def sound_file() -> Path | None:
        # Replaceable by the user, in any letter case; named in the message when missing.
        return sound_path() or ASSETS_DIR / GOKU_SOUND_NAME

    @classmethod
    def create_recognizer(cls):
        return create_pose_detector(cls.pose_detector)

    @staticmethod
    def detect(recognizer, image: mp.Image, timestamp_ms: int):
        return recognizer.recognize_pose(image, timestamp_ms)
    detect_interval = 0.066
    manual_keys = False
    detect_while_vanished = True

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        # How long the gesture is held, to vanish and to come back: set on the SETTINGS tab.
        self.hold_seconds = GOKU_HOLD_SECONDS
        self.hold = HoldTracker(hold_seconds=self.hold_seconds)
        self.countdown: int | None = None
        self.lines: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.mask_at = float("-inf")
        self.region: np.ndarray | None = None

    def detection_image(self, frame: np.ndarray) -> np.ndarray:
        return half_resolution_rgb(frame)

    def on_detection(self, posed, now: float) -> None:
        fired = self.hold.update(bool(posed), now)
        remaining = self.hold.remaining(now)
        countdown = None if remaining is None else int(np.ceil(remaining * 4))
        if countdown is not None and countdown != self.countdown:
            print(f"[Goku] {t('goku.hold', seconds=remaining)}")
        self.countdown = countdown
        if not fired:
            return
        if self.phase == "ready":
            self.vanish(now)
        elif self.phase == "vanished":
            self.phase = "appearing"
            self.started = now
            if self.sound is not None:
                self.sound.play()
        self.region = None
        self.mask = None

    def configure(self, settings) -> None:
        if settings.goku_hold != self.hold_seconds:
            self.hold_seconds = settings.goku_hold
            # A pose being held starts counting again with the new time.
            self.hold = HoldTracker(hold_seconds=self.hold_seconds)

    def reset(self) -> None:
        super().reset()
        self.hold = HoldTracker(hold_seconds=self.hold_seconds)
        self.region = None
        self.mask = None

    def render(self, info: FrameInfo) -> np.ndarray:
        if self.phase == "ready":
            return info.frame
        if self.phase == "vanished":
            return info.background
        width = info.frame.shape[1]
        if self.lines is None or self.lines.shape[1] != width:
            self.lines = make_speed_lines(width)
        if self.mask is None or info.now - self.mask_at >= 0.05:
            self.mask = self.segment(info.frame, info.timestamp_ms)
            self.mask_at = info.now
        if self.region is None:
            self.region = teleport_region(self.mask)
        age = info.now - self.started
        progress = min(1.0, age / GOKU_EFFECT_SECONDS)
        vanishing = self.phase == "vanishing"
        display = render_teleport(
            info.frame, info.background, self.mask, self.region, self.lines,
            progress if vanishing else 1.0 - progress, age,
        )
        if progress >= 1.0:
            self.phase = "vanished" if vanishing else "ready"
            self.started = None
            self.mask = None
            self.mask_at = float("-inf")
            if vanishing:
                print(f"[Goku] {t('goku.vanished')}")
        return display


class ItachiMode(Mode):
    """Hands together at the chest: the body leaves as crows over a red room; again to come back."""

    name = "itachi"
    models = (HAND_MODEL, FACE_MODEL)
    create_recognizer = staticmethod(create_chest_hands_detector)

    @staticmethod
    def detect(recognizer, image: mp.Image, timestamp_ms: int):
        return recognizer.recognize_pose(image, timestamp_ms)
    detect_interval = 0.066
    detect_while_vanished = True

    def __init__(self, segment: Segment, sound=None):
        super().__init__(segment, sound)
        self.hold = HoldTracker(hold_seconds=ITACHI_HOLD_SECONDS, grace_seconds=0.2)
        self.flock: CrowFlock | None = None
        self.tint = BloodTint()
        self.vanished_frame: np.ndarray | None = None

    def detection_image(self, frame: np.ndarray) -> np.ndarray:
        return half_resolution_rgb(frame)

    def on_detection(self, posed, now: float) -> None:
        # The hands must part before the gesture counts again.
        if not self.hold.update(bool(posed), now):
            return
        if self.phase == "ready":
            self.vanish(now)
        elif self.phase == "vanished":
            self.reappear()

    def vanish(self, now: float) -> None:
        super().vanish(now)
        self.flock = None
        self.vanished_frame = None

    def reappear(self) -> None:
        """While invisible, the crows rebuild the person (also with R); otherwise straight back."""
        if self.phase != "vanished":
            self.reset()
            return
        # The flock is captured from the person back in the frame, at the next frame.
        self.phase = "appearing"
        self.started = None
        self.flock = None

    def reset(self) -> None:
        super().reappear()
        self.hold = HoldTracker(hold_seconds=ITACHI_HOLD_SECONDS, grace_seconds=0.2)
        self.flock = None
        self.vanished_frame = None

    def background_changed(self) -> None:
        self.vanished_frame = None

    def render(self, info: FrameInfo) -> np.ndarray:
        if self.phase == "ready":
            return info.frame
        if self.phase == "vanished":
            if self.vanished_frame is None:
                self.vanished_frame = self.tint.blend(info.background, ITACHI_EFFECT_SECONDS)
            return self.vanished_frame
        appearing = self.phase == "appearing"
        if self.flock is None:
            # Silhouette captured once: the crows do not follow the person.
            self.flock = make_flock(info.frame, self.segment(info.frame, info.timestamp_ms))
            if self.flock is None:
                print(f"[{self.title}] {t('itachi.no_person')}")
                if appearing:
                    self.phase = "vanished"
                    return self.render(info)
                self.reset()
                return info.frame
            if appearing:
                self.started = info.now
        age = info.now - self.started
        display = render_flock(info.background, self.flock, self.tint, age, appearing)
        if age >= ITACHI_EFFECT_SECONDS:
            self.phase = "ready" if appearing else "vanished"
            self.started = None
            self.flock = None
            self.vanished_frame = None if appearing else display
            return info.frame if appearing else display
        return display


# In panel order: also the 1-6 keys.
MODES: dict[str, type[Mode]] = {
    mode.name: mode for mode in (NormalMode, NarutoMode, GokuMode, ParticlesMode, AshMode, ItachiMode)
}
