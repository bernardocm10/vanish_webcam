"""Turning the video effects off and on: the saved preference, the LIVE tab switch and the loop."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from vanishcam import app, detectors, segmentation
from vanishcam.control_panel import PanelRenderer, PanelView, panel_height
from vanishcam.user_data import Settings, UserData
from . import test_quick_start
from .test_video_output import TEST_SHORTCUTS, InlineRecognizer, app_mocks, arguments, video_clock

# V seen from 4.3, the first detection after the calibration: with the effects on it starts at 4.62.
TIMES = (0, 4.1, 4.3, 4.45, 4.62, 5.0, 8.4)


class EffectsSettingTests(unittest.TestCase):
    def test_saved_with_the_other_preferences(self):
        with tempfile.TemporaryDirectory() as folder:
            data = UserData(Path(folder))
            self.assertTrue(data.load().effects_enabled)
            data.save(Settings(effects_enabled=False, quick_start=True))
            loaded = data.load()
            self.assertEqual((loaded.effects_enabled, loaded.quick_start), (False, True))
            data.settings_file.write_text('{"effects_enabled": "no"}', encoding="utf-8")
            self.assertTrue(data.load().effects_enabled)  # Only an explicit false turns them off.


class EffectsSwitchPanelTests(unittest.TestCase):
    def actions(self, view):
        image, regions = PanelRenderer().render(view)
        self.assertEqual(image.shape[0], panel_height(PanelView("normal", "")))  # Same height either way.
        return [region.action for region in regions]

    def test_switch_on_the_live_tab(self):
        actions = self.actions(PanelView("normal", "", shortcuts=TEST_SHORTCUTS))
        self.assertIn(("effects_enabled", False), actions)
        self.assertIn(("vanish",), actions)
        self.assertIn(("reappear",), actions)

    def test_off_the_manual_keys_wait_but_the_effect_can_still_be_chosen(self):
        actions = self.actions(PanelView("normal", "", effects_enabled=False, shortcuts=TEST_SHORTCUTS))
        self.assertIn(("effects_enabled", True), actions)
        self.assertNotIn(("vanish",), actions)
        self.assertNotIn(("reappear",), actions)
        self.assertIn(("menu", "mode"), actions)

    def test_switch_sits_above_the_effect_selector(self):
        _, regions = PanelRenderer().render(PanelView("normal", ""))
        switch = next(r for r in regions if r.action[0] == "effects_enabled")
        selector = next(r for r in regions if r.action == ("menu", "mode"))
        self.assertLess(switch.box[3], selector.box[1])


class EffectsLoopTests(unittest.TestCase):
    def run_loop(self, effects_enabled=True, actions=(), keys=None):
        """The app with a V held from the first detection; returns what was shown and what was saved."""
        capture = Mock()
        frames = [np.full((24, 40, 3), 10 + 30 * index, np.uint8) for index in range(len(TIMES))]
        read, clock = video_clock(frames, TIMES)
        capture.read.side_effect = read
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "parse_args", return_value=arguments(virtual_camera=False)))
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            panel, user_data = app_mocks(mocks, Mock(), Mock(), actions=actions)
            user_data.save(Settings(shortcuts=TEST_SHORTCUTS, effects_enabled=effects_enabled))
            mocks.enter_context(patch.object(segmentation, "person_mask", return_value=np.ones((24, 40), np.float32)))
            mocks.enter_context(patch.object(detectors, "recognize_gesture", return_value=("Victory", 0.9)))
            mocks.enter_context(patch.object(app, "AsyncRecognizer", InlineRecognizer))
            mocks.enter_context(patch.object(app.time, "perf_counter", side_effect=clock))
            for name in ("namedWindow", "resizeWindow", "destroyAllWindows"):
                mocks.enter_context(patch.object(app.cv2, name))
            keys = list(keys or [0] * (len(TIMES) - 1)) + [ord("q")]
            mocks.enter_context(patch.object(app.cv2, "waitKeyEx", side_effect=keys))
            mocks.enter_context(patch("builtins.print"))
            self.assertEqual(app.run(), 0)
            saved = user_data.load()
        return frames, panel, saved

    def test_off_neither_the_gesture_nor_the_keys_vanish(self):
        frames, panel, saved = self.run_loop(effects_enabled=False, keys=[0, 0, ord("v"), 0, 0, 0])
        for index in range(2, len(TIMES)):
            np.testing.assert_array_equal(panel.frames[index], frames[index])
        self.assertFalse(panel.views[-1].effects_enabled)
        self.assertFalse(saved.effects_enabled)

    def test_turning_off_mid_effect_brings_the_person_back_and_is_saved(self):
        actions = [[]] * 5 + [[("effects_enabled", False)]]
        frames, panel, saved = self.run_loop(actions=actions)
        self.assertTrue(np.any(panel.frames[5] != frames[5]))  # Dissolving...
        np.testing.assert_array_equal(panel.frames[6], frames[6])  # ...back right after the switch.
        self.assertFalse(saved.effects_enabled)

    def test_turning_back_on_is_saved(self):
        _, _, _, saved = test_quick_start.QuickStartLoopTests("test_the_settings_switch_is_saved").run_loop(
            (0, 0.5, 1.0), (0, 0, ord("q")), lambda ms: test_quick_start.person_at(80, 120),
            actions=([("effects_enabled", False)], [("effects_enabled", True)]))
        self.assertTrue(saved.effects_enabled)


if __name__ == "__main__":
    unittest.main()
