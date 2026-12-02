"""Preferences that survive a restart: last mode, chosen background and the image gallery.

Everything lives in one folder per user (settings.json plus a backgrounds/ copy of
each image), so the gallery keeps working even if the original file is moved.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .effects.goku import HOLD_SECONDS as GOKU_HOLD_SECONDS, valid_hold
from .i18n import t
from .memes import Memes
from .shortcuts import Shortcuts

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_GALLERY = 7


def config_dir() -> Path:
    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / "VanishCam"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "VanishCam"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vanishcam"


@dataclass
class Settings:
    mode: str | None = None
    background: Path | None = None
    camera: str | None = None  # By name: the numbers shift when a webcam is unplugged.
    detached: bool = False  # The video in its own window.
    shortcuts: Shortcuts = field(default_factory=Shortcuts)
    memes: Memes = field(default_factory=Memes)
    quick_start: bool = False  # Start without capturing the room.
    goku_hold: float = GOKU_HOLD_SECONDS  # How long Goku's gesture is held to vanish or come back.
    effects_enabled: bool = True  # Off: no gesture vanishes you; the memes still work.


class UserData:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.settings_file = self.root / "settings.json"
        self.backgrounds_dir = self.root / "backgrounds"
        self.memes_dir = self.root / "memes"

    @classmethod
    def default(cls) -> "UserData":
        return cls(config_dir())

    def load(self) -> Settings:
        try:
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return Settings()
        if not isinstance(data, dict):
            return Settings()
        mode = data.get("mode") if isinstance(data.get("mode"), str) else None
        background = data.get("background")
        # A picture deleted in the meantime falls back to the real background.
        if not isinstance(background, str) or not Path(background).is_file():
            background = None
        camera = data.get("camera") if isinstance(data.get("camera"), str) else None
        detached = data.get("detached") is True
        shortcuts = Shortcuts.from_json(data.get("shortcuts"))
        memes = Memes.from_json(data.get("memes"), self.root)
        quick_start = data.get("quick_start") is True
        goku_hold = valid_hold(data.get("goku_hold")) or GOKU_HOLD_SECONDS
        effects_enabled = data.get("effects_enabled") is not False
        return Settings(mode, Path(background) if background else None, camera, detached, shortcuts, memes,
                        quick_start, goku_hold, effects_enabled)

    def save(self, settings: Settings) -> None:
        data = {
            "mode": settings.mode,
            "background": str(settings.background) if settings.background else None,
            "camera": settings.camera,
            "detached": settings.detached,
            "shortcuts": settings.shortcuts.to_json(),
            "memes": settings.memes.to_json(self.root),
            "quick_start": settings.quick_start,
            "goku_hold": settings.goku_hold,
            "effects_enabled": settings.effects_enabled,
        }
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = self.settings_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(temporary, self.settings_file)
        except OSError as error:
            # Failing to save the preferences must not stop the webcam.
            print(f"[VanishCam] {t('prefs.save_failed', error=error)}")

    def gallery(self) -> list[Path]:
        """Gallery images, newest first."""
        if not self.backgrounds_dir.is_dir():
            return []
        images = [
            path for path in self.backgrounds_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        return sorted(images, key=lambda path: (path.stat().st_mtime, path.name), reverse=True)

    def import_image(self, source: Path) -> Path:
        """Copy an image into the gallery; the oldest ones go beyond MAX_GALLERY."""
        source = Path(source)
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(t("gallery.unsupported", name=source.name))
        self.backgrounds_dir.mkdir(parents=True, exist_ok=True)
        if source.parent.resolve() == self.backgrounds_dir.resolve():
            return source
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in source.stem)[:40] or "background"
        target = self.backgrounds_dir / f"{time.time_ns()}-{stem}{source.suffix.lower()}"
        shutil.copyfile(source, target)
        for old in self.gallery()[MAX_GALLERY:]:
            old.unlink(missing_ok=True)
        return target

    def import_meme(self, gesture: str, source: Path) -> Path:
        """Copy a gesture's picture into memes/, replacing the one it had."""
        source = Path(source)
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(t("gallery.unsupported", name=source.name))
        self.memes_dir.mkdir(parents=True, exist_ok=True)
        target = self.memes_dir / f"{gesture}-{time.time_ns()}{source.suffix.lower()}"
        shutil.copyfile(source, target)
        for old in self.memes_dir.glob(f"{gesture}-*"):
            if old != target:
                old.unlink(missing_ok=True)
        return target

    def remove_image(self, path: Path) -> None:
        path = Path(path)
        # Only the gallery copies: never the user's original files.
        if path.parent.resolve() == self.backgrounds_dir.resolve():
            path.unlink(missing_ok=True)


def picker_command() -> list[str] | None:
    """The native file-open dialog of this system, as a command that prints the chosen path."""
    system = platform.system()
    title, label = t("picker.title"), t("picker.filter")
    if system == "Windows":
        script = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$d = New-Object System.Windows.Forms.OpenFileDialog;"
            f"$d.Title = '{title}';"
            f"$d.Filter = '{label}|*.jpg;*.jpeg;*.png;*.bmp;*.webp';"
            "if ($d.ShowDialog() -eq 'OK') { [Console]::OutputEncoding = [Text.Encoding]::UTF8; $d.FileName }"
        )
        return ["powershell", "-NoProfile", "-STA", "-Command", script]
    if system == "Darwin":
        return ["osascript", "-e", f'POSIX path of (choose file of type {{"public.image"}} with prompt "{title}")']
    patterns = " ".join(f"*{suffix} *{suffix.upper()}" for suffix in IMAGE_SUFFIXES)
    if shutil.which("zenity"):
        return ["zenity", "--file-selection", f"--title={title}", f"--file-filter={label} | {patterns}"]
    if shutil.which("kdialog"):
        return ["kdialog", "--title", title, "--getopenfilename", str(Path.home()), patterns]
    return None


def pick_image_file() -> Path | None:
    """Blocking: run it off the video thread. None if cancelled."""
    command = picker_command()
    if command is None:
        raise RuntimeError(t("picker.missing"))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", creationflags=flags)
    chosen = result.stdout.strip()
    return Path(chosen) if result.returncode == 0 and chosen else None
