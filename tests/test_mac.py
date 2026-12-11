"""Mac support (2026-12-10), tested on any computer: the macOS commands (open, osascript, pbcopy) and AppKit are
replaced by fakes, so these check what Yuna WOULD run on a Mac."""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atlas import hostos, macos  # noqa: E402
from atlas.ui import buddy  # noqa: E402


class Done:
    def __init__(self, rc=0, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def make_app(folder: Path, name: str, bundle_id: str) -> None:
    c = folder / (name + ".app") / "Contents"
    c.mkdir(parents=True)
    with open(c / "Info.plist", "wb") as f:
        plistlib.dump({"CFBundleIdentifier": bundle_id, "CFBundleName": name}, f)


class AppIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        make_app(self.tmp, "ChatGPT", "com.openai.chat")
        make_app(self.tmp, "Calculator", "com.apple.calculator")
        make_app(self.tmp, "TextEdit", "com.apple.TextEdit")
        self.p = [mock.patch.object(macos, "APP_DIRS", (str(self.tmp),)),
                  mock.patch.object(macos, "INDEX", self.tmp / "index.json")]
        for p in self.p:
            p.start()

    def tearDown(self):
        for p in self.p:
            p.stop()

    def test_scans_bundles_with_ids(self):
        apps = {a["Name"]: a for a in macos.app_index(refresh=True)}
        self.assertEqual(apps["ChatGPT"]["AppID"], "com.openai.chat")
        self.assertTrue(apps["Calculator"]["Path"].endswith("Calculator.app"))

    def test_shared_find_app_uses_mac_list_and_aliases(self):
        from atlas import apps
        with mock.patch.object(apps, "app_index", macos.app_index), \
                mock.patch.object(apps, "ALIASES", {**apps.ALIASES, **macos.ALIASES}):
            self.assertEqual(apps.find_app("notepad")["Name"], "TextEdit")   # Windows name -> Mac app
            self.assertEqual(apps.find_app("codex")["Name"], "ChatGPT")
            self.assertEqual(apps.find_app("calc")["Name"], "Calculator")
            self.assertIsNone(apps.find_app("photoshop"))

    def test_open_app_runs_open_dash_a(self):
        from atlas import apps
        calls = []
        with mock.patch.object(apps, "app_index", macos.app_index), \
                mock.patch.object(apps, "ALIASES", {**apps.ALIASES, **macos.ALIASES}), \
                mock.patch.object(macos.subprocess, "run", side_effect=lambda c, **k: calls.append(c) or Done()):
            win, secs = macos.open_app("notepad", "/tmp/note.txt")
        self.assertEqual(calls[0][:2], ["open", "-a"])
        self.assertTrue(calls[0][2].endswith("TextEdit.app"))
        self.assertEqual(calls[0][3], "/tmp/note.txt")
        self.assertEqual(win.window_text(), "TextEdit")


class AppleScriptTests(unittest.TestCase):
    def test_quotes_are_escaped(self):
        self.assertEqual(macos._q('My "App" \\ x'), '"My \\"App\\" \\\\ x"')

    def test_permission_error_is_plain_words(self):
        with mock.patch.object(macos.subprocess, "run", return_value=Done(1, "", "System Events got an error: osascript is not allowed assistive access. (-1719)")):
            with self.assertRaises(PermissionError) as e:
                macos.osa('tell application "System Events" to keystroke "v"')
        self.assertIn("Accessibility", str(e.exception))

    def test_type_into_pastes_and_enters_only_for_ai_apps(self):
        from atlas import apps
        runs = []

        def fake_run(cmd, **k):
            runs.append((cmd, k.get("input")))
            return Done()
        for app, expect_enter in (({"Name": "ChatGPT", "AppID": "com.openai.chat", "Path": "/A/ChatGPT.app"}, True),
                                  ({"Name": "Mail", "AppID": "com.apple.mail", "Path": "/A/Mail.app"}, False)):
            runs.clear()
            with mock.patch.object(apps, "find_app", return_value=app), \
                    mock.patch.object(macos.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(macos.time, "sleep"):
                r = macos.type_into(app["Name"], "hello there", enter=True)
            scripts = [c[2] for c, _ in runs if c[0] == "osascript"]
            self.assertIn((["pbcopy"], "hello there"), runs)
            self.assertTrue(any('keystroke "v" using command down' in s for s in scripts))
            self.assertEqual(any("key code 36" in s for s in scripts), expect_enter, app["Name"])
            self.assertEqual(r["entered"], expect_enter)

    def test_bring_to_front_activates_matching_app(self):
        seen = []

        def fake_osa(script, timeout=15):
            seen.append(script)
            return "Finder, ChatGPT, Yuna" if "every application process" in script else ""
        with mock.patch.object(macos, "osa", side_effect=fake_osa):
            self.assertTrue(macos.bring_to_front("chatgpt", 1))
        self.assertTrue(any('tell application "ChatGPT" to activate' in s for s in seen))

    def test_bring_to_front_page_or_file_is_not_an_error(self):
        with mock.patch.object(macos, "running_apps", return_value=["Finder"]), \
                mock.patch.object(macos, "app_index", return_value=[{"Name": "Finder"}]), \
                mock.patch.object(macos.time, "sleep"):
            self.assertTrue(macos.bring_to_front("YouTube", 1))


class HostTests(unittest.TestCase):
    def test_mac_browser_list_prefers_chrome(self):
        c = hostos._mac_browsers()
        self.assertTrue(c[0].replace("\\", "/").endswith("Google Chrome.app/Contents/MacOS/Google Chrome"), c[0])

    def test_no_window_flag_only_on_windows(self):
        self.assertEqual(hostos.NO_WINDOW, 0x08000000 if os.name == "nt" else 0)

    def test_open_path_on_mac_uses_open(self):
        with mock.patch.object(hostos, "IS_WIN", False), mock.patch.object(hostos, "IS_MAC", True), \
                mock.patch.object(hostos.subprocess, "Popen") as p:
            hostos.open_path("/Users/x/Downloads")
        p.assert_called_once_with(["open", "/Users/x/Downloads"])


class BuddyMacTests(unittest.TestCase):
    def fake_appkit(self):
        R = types.SimpleNamespace
        frame = R(origin=R(x=0, y=0), size=R(width=1440, height=900))
        vis = R(origin=R(x=0, y=70), size=R(width=1440, height=805))   # Dock 70 at the bottom, menu bar 25 on top
        scr = R(frame=lambda: frame, visibleFrame=lambda: vis)
        m = types.ModuleType("AppKit")
        m.NSScreen = R(mainScreen=lambda: scr)
        m.NSEvent = R(mouseLocation=lambda: R(x=100, y=800))
        return m

    def test_work_area_and_cursor_in_top_left_points(self):
        with mock.patch.dict(sys.modules, {"AppKit": self.fake_appkit()}), mock.patch.object(buddy, "IS_MAC", True):
            self.assertEqual(buddy._work_area(), (0, 25, 1440, 830))
            self.assertEqual(buddy._mac_cursor(), (100, 100))
            self.assertEqual(buddy._scale(), 1.0)


class MacImportTests(unittest.TestCase):
    def test_app_starts_on_a_mac_without_windows_modules(self):
        """Pretend to be a Mac and import everything the app loads: nothing Windows-only may be imported, and the Mac
        engine, app control and buddy paths must be the ones chosen."""
        code = r'''
import sys, builtins, urllib.request, http.server, webbrowser, subprocess, sqlite3, json, wave, ctypes, uuid, ssl, email, html.parser, glob, plistlib, difflib, shutil, socket
sys.platform = "darwin"
real = builtins.__import__
def imp(name, *a, **k):
    if name.split(".")[0] in ("pywinauto", "win32clipboard", "clr", "System", "pythonnet"):
        raise ImportError("windows-only module on a Mac: " + name)
    return real(name, *a, **k)
builtins.__import__ = imp
import atlas.apps as apps, atlas.services as s, atlas.assistant, atlas.ui.server, atlas.ui.buddy as b
import atlas.deepsearch, atlas.messaging, atlas.weather, atlas.browser, atlas.agent
assert s.LLM_CMD[0].replace("\\", "/").endswith("engine/mac/llama/llama-server"), s.LLM_CMD[0]
assert "-dev" not in s.LLM_CMD and s.EARS_CMD == []
assert apps.open_app.__module__ == "atlas.macos" and apps.type_into.__module__ == "atlas.macos"
assert apps.ALIASES["notepad"] == "TextEdit" and b.IS_MAC
print("mac-ok")
'''
        r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertIn("mac-ok", r.stdout, r.stderr[-2000:])


class InstallerTests(unittest.TestCase):
    """The Mac installer lives in the published Yuna repository (Install-on-Mac/)."""
    INST = ROOT / "Install-on-Mac"

    @unittest.skipUnless((ROOT / "Install-on-Mac").exists(), "installer folder not in this copy")
    def test_scripts_are_valid_bash_with_unix_line_endings(self):
        for f in ("install.sh", "Install Yuna.command"):
            data = (self.INST / f).read_bytes()
            self.assertNotIn(b"\r\n", data, f)
            self.assertTrue(data.startswith(b"#!/bin/bash"), f)
            bash = "bash"
            if os.name == "nt":
                git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
                if not git_bash.exists():
                    self.skipTest("no bash on this computer")
                bash = str(git_bash)
            r = subprocess.run([bash, "-n", str(self.INST / f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    @unittest.skipUnless((ROOT / "Install-on-Mac").exists(), "installer folder not in this copy")
    def test_installer_pins_official_sources_and_checksums(self):
        s = (self.INST / "install.sh").read_text(encoding="utf-8")
        for must in ("github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG", "huggingface.co/ggml-org/Qwen3.5-4B-GGUF",
                     "github.com/astral-sh/uv/releases/download", "github.com/thewh1teagle/kokoro-onnx/releases",
                     "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14", "NSMicrophoneUsageDescription"):
            self.assertIn(must, s)
        self.assertNotIn("sudo", s)

    @unittest.skipUnless((ROOT / "Install-on-Mac").exists(), "installer folder not in this copy")
    def test_installer_uses_mlx_on_apple_silicon(self):
        import re
        s = (self.INST / "install.sh").read_text(encoding="utf-8")
        # the MLX model comes from one fixed Hugging Face commit, every file checksummed
        self.assertRegex(s, r"huggingface\.co/mlx-community/Qwen3\.5-4B-MLX-4bit/resolve/[0-9a-f]{40}\"")
        files = re.search(r'MLX_FILES="([^"]+)"', s).group(1).split()
        self.assertIn("model.safetensors:5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db", files)
        for line in files:
            name, sha = line.split(":")
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        self.assertIn('"mlx-lm==0.32.2" "llguidance==1.9.1"', s)
        self.assertIn('ENGINE="mlx"', s)
        self.assertIn("-ge 14", s)   # MLX needs macOS 14+; older macOS keeps llama.cpp


if __name__ == "__main__":
    unittest.main()
