"""Atlas's hands. Safety rules are enforced here in code, not left to the AI:
- shell commands ALWAYS ask the owner first (also when a crystal replays them)
- files only inside the workspace folder; overwriting an existing file asks first
- browser only opens http(s) links
"""
import os
import re
import subprocess
import webbrowser
from pathlib import Path
from typing import Callable


POWERSHELL = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


class ToolError(Exception):
    pass


def ask_console(question: str) -> bool:
    try:
        return input(f"\n  ?? {question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False   # non-interactive: never auto-approve


class Tools:
    SPECS = {
        "read_file":  ("Read a text file in the workspace.", {"path": "relative path"}),
        "write_file": ("Create or replace a text file in the workspace.", {"path": "relative path", "content": "full text"}),
        "list_dir":   ("List files in a workspace folder.", {"path": "relative folder, '.' for top"}),
        "open_url":   ("Open a web page in the owner's browser.", {"url": "full http(s) URL"}),
        "shell":      ("Run a PowerShell command in the workspace (owner must approve). Never use it to open websites: use open_url, once per link.", {"command": "PowerShell command"}),
        "web_read":   ("Read the text of a web page (read-only).", {"url": "full http(s) URL"}),
        "copy_file_to_clipboard": ("Put a workspace file's text on the clipboard, ready to paste.", {"path": "relative path"}),
        "fill_template": ("ONLY when the owner names an existing template file: copy it, replacing {{name}} placeholders.",
                          {"template": "template path", "output": "new file path", "values": "name=value; name=value"}),
    }
    ACTS = {"write_file", "open_url", "shell", "copy_file_to_clipboard", "fill_template"}   # steps that change something

    def __init__(self, workspace: Path, ask: Callable[[str], bool] = ask_console, open_browser: bool = True):
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.ask = ask
        self.open_browser = open_browser
        self.on_write: Callable[[str], None] | None = None      # told the workspace-relative path of every file written

    def describe(self) -> str:
        return "\n".join(f"- {n}({', '.join(f'{k}: {v}' for k, v in a.items())}): {d}"
                         for n, (d, a) in self.SPECS.items())

    def run(self, name: str, args: dict) -> str:
        if name not in self.SPECS:
            raise ToolError(f"unknown tool {name!r}")
        if not isinstance(args, dict):
            raise ToolError("args must be an object")
        try:
            return getattr(self, name)(**args)
        except TypeError as e:
            raise ToolError(f"bad arguments for {name}: {e}") from None

    # ---------- helpers ----------
    def _safe(self, path: str) -> Path:
        p = (self.workspace / str(path)).resolve()
        if p != self.workspace and self.workspace not in p.parents:
            raise ToolError(f"blocked: {path!r} is outside the workspace")
        return p

    # ---------- tools ----------
    def read_file(self, path: str) -> str:
        p = self._safe(path)
        if not p.is_file():
            raise ToolError(f"no such file: {path}")
        return p.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str, content: str) -> str:
        p = self._safe(path)
        if p.exists() and not self.ask(f"Overwrite existing file {path}?"):
            raise ToolError(f"owner declined overwriting {path}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content), encoding="utf-8")
        if self.on_write:
            self.on_write(p.relative_to(self.workspace).as_posix())
        return f"wrote {len(str(content))} characters to {path}"

    def list_dir(self, path: str = ".") -> str:
        p = self._safe(path)
        if not p.is_dir():
            raise ToolError(f"no such folder: {path}")
        items = sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())
        return "\n".join(items) or "(empty)"

    def open_url(self, url: str) -> str:
        url = str(url).strip()
        if not url.startswith(("http://", "https://")):
            raise ToolError("only http(s) links can be opened")
        if self.open_browser:
            webbrowser.open(url)
        return f"opened {url}" + ("" if self.open_browser else " (dry run)")

    def shell(self, command: str) -> str:
        if re.search(r"https?://", str(command)):     # websites go through open_url (safe, http(s) only, one per link)
            raise ToolError("shell is not used for websites: call open_url once for each link instead")
        if not self.ask(f"Atlas wants to run this command:\n     {command}\n  Allow?"):
            raise ToolError("owner declined the command")
        r = subprocess.run([POWERSHELL, "-NoProfile", "-Command", command], cwd=self.workspace,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            raise ToolError(f"command failed (exit {r.returncode}): {out[:500]}")
        return out or "(no output)"

    # ---------- added for the daily-tasks benchmark ----------
    def web_read(self, url: str) -> str:
        import html
        import re
        import urllib.request
        url = str(url).strip()
        if not url.startswith(("http://", "https://")):
            raise ToolError("only http(s) links can be read")
        req = urllib.request.Request(url, headers={"User-Agent": "AtlasLocalAgent/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read(2_000_000).decode("utf-8", errors="replace")
        except Exception as e:
            raise ToolError(f"could not read {url}: {e}") from None
        raw = re.sub(r"(?is)<(script|style|nav|footer|header|sup)[^>]*>.*?</\1>", " ", raw)
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
        return re.sub(r"\s+", " ", text).strip()[:6000]

    def copy_file_to_clipboard(self, path: str) -> str:
        text = self.read_file(path)
        r = subprocess.run([POWERSHELL, "-NoProfile", "-Command", "$input | Set-Clipboard"],
                           input=text, capture_output=True, text=True, encoding="utf-8", timeout=30)
        if r.returncode != 0:
            raise ToolError(f"clipboard failed: {r.stderr.strip()[:200]}")
        return f"copied {len(text)} characters from {path} to the clipboard"

    def fill_template(self, template: str, output: str, values: str) -> str:
        import re
        text = self.read_file(template)
        pairs = {}
        # the model separates pairs with ";", newlines OR commas; a comma only splits when a new "key=" follows,
        # so values like "$4,000" or "design, copy and ads" stay whole
        for part in re.split(r"[;\n]|,\s*(?=\w+\s*=)", str(values)):
            if "=" in part:
                k, v = part.split("=", 1)
                pairs[k.strip()] = v.strip()
        for k, v in pairs.items():
            text = text.replace("{{" + k + "}}", v)
        import re
        left = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)))
        self.write_file(output, text)
        if left:
            names = sorted(set(re.findall(r"\{\{(\w+)\}\}", self.read_file(template))))
            return (f"created {output} from {template}; unfilled: {', '.join(left)}. Call fill_template again "
                    "with ALL values, using exactly these names: " + ", ".join(k + "=..." for k in names))
        return f"created {output} from {template}"
