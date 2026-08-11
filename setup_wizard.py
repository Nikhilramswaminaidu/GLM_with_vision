"""glm-vision-bridge setup wizard.

Run this from the repo root and it will:

  1. (Optional) Fill in your name/email/homepage for pyproject.toml + LICENSE —
     only needed if you plan to re-publish under your own name. Skip if you're
     just using it.
  2. Install the package in EDITABLE mode (`pip install -e .`) so the
     `glm-vision-bridge` command is on PATH AND your edits to this folder take
     effect immediately. (This is the point of cloning vs. a frozen pipx
     install — you can change the code.)
  3. Ask for your Ollama connection (Cloud key OR local ollama URL).
  4. Register the MCP server with Claude Code (user scope).

It NEVER writes your Ollama API key to a file in this folder — the key is passed
to `claude mcp add -e ...` (stored in your Claude Code user config) or printed
for you to paste manually.

Usage:
    python setup_wizard.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYPROJECT = HERE / "pyproject.toml"
LICENSE = HERE / "LICENSE"

NAME_PH = "<YOUR NAME>"
HOME_PH = "<YOUR_HOMEPAGE_URL>"

# Tools the registered server exposes (printed after a successful register).
TOOLS = "describe_image, describe_clipboard_image, describe_video, analyze_medical_image"


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    return input(f"{prompt}{suffix}: ").strip() or default


def _replace_in_file(path: Path, mapping: dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    for old, new in mapping.items():
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


def fill_identity() -> None:
    print("\n--- Step 1: package identity (press Enter to skip) ---")
    print("Only needed if you re-publish this package under your own name.")
    py_text = PYPROJECT.read_text(encoding="utf-8")
    has_placeholders = NAME_PH in py_text or HOME_PH in py_text or NAME_PH in LICENSE.read_text(encoding="utf-8")
    if not has_placeholders:
        print("  -> Identity already filled in pyproject.toml/LICENSE. Nothing to do.")
        print("     (Edit them by hand if you fork and re-publish under your name.)")
        return

    name = _ask("Your name (for LICENSE + pyproject 'authors')")
    email = _ask("Your email (optional)")
    homepage = _ask("Homepage URL (optional)")

    changed_py = False
    if name:
        py_text = py_text.replace(NAME_PH, name)
        changed_py = True
    if email:
        m = re.search(r"^authors = \[.*\]$", py_text, re.MULTILINE)
        if m:
            line = m.group(0)
            py_text = py_text.replace(line, line[:-2].rstrip() + f', email = "{email}" }}]')
            changed_py = True
    if homepage:
        py_text = py_text.replace(HOME_PH, homepage)
        changed_py = True

    if changed_py:
        PYPROJECT.write_text(py_text)
    if name:
        _replace_in_file(LICENSE, {NAME_PH: name})

    if changed_py or name:
        print(f"  -> wrote identity into {PYPROJECT.name}" + (" and " + LICENSE.name if name else ""))
    else:
        print("  -> skipped (placeholders remain; edit by hand if you publish).")


def install_package() -> str | None:
    print("\n--- Step 2: install the package (editable) ---")
    print("  Editable install (`pip install -e .`) puts `glm-vision-bridge` on PATH")
    print("  AND keeps this folder live — your edits take effect with no reinstall.")
    if shutil.which("pipx"):
        print("Found pipx — but pipx makes a frozen copy, which defeats 'edit and run'.")
        print("Using editable pip instead. (Remove pipx from PATH if you prefer pipx.)")
    cmd = [sys.executable, "-m", "pip", "install", "-e", "."]
    print("Running: " + " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(HERE))
    except subprocess.CalledProcessError as e:
        print(f"  !! install failed (exit {e.returncode}). Fix the error and re-run,")
        print("     or install manually with `pip install -e .`.")
        return None
    return "glm-vision-bridge"


def ollama_env() -> dict[str, str]:
    print("\n--- Step 3: Ollama connection ---")
    print("  Ollama Cloud needs an API key (https://ollama.com/settings/keys).")
    print("  Local `ollama serve` needs no key (set OLLAMA_URL instead).")
    choice = _ask("Use [c]loud or [l]ocal?", "c").lower()
    env: dict[str, str] = {}
    if choice.startswith("l"):
        env["OLLAMA_URL"] = _ask("OLLAMA_URL", "http://localhost:11434")
    else:
        key = _ask("OLLAMA_API_KEY (sk-...)")
        if not key:
            print("  !! No key entered — you can register manually later.")
        env["OLLAMA_API_KEY"] = key
    return env


def register(cmd_name: str, env: dict[str, str]) -> None:
    print("\n--- Step 4: register with Claude Code ---")
    args = ["claude", "mcp", "add", "-s", "user", "glm-vision-bridge"]
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    args += ["--", cmd_name]

    if shutil.which("claude"):
        print("Running: " + " ".join(args))
        try:
            subprocess.run(args, check=True)
            print("\n  -> Registered (user scope). Restart Claude Code to use it.")
            print(f"     GLM will then have: {TOOLS}.")
            return
        except subprocess.CalledProcessError as e:
            print(f"\n  !! `claude mcp add` failed (exit {e.returncode}).")
    else:
        print("`claude` CLI not found on PATH.")

    print("\nRun this command yourself:")
    print("  " + " ".join(args))
    print("\nOr copy .mcp.json.example to .mcp.json in your project and fill in the key.")
    print("(No file in this folder contains your key — only the Claude config will.)")


def main() -> int:
    print("=== glm-vision-bridge setup wizard ===")
    print(f"Folder: {HERE}")
    fill_identity()
    cmd_name = install_package()
    env = ollama_env()
    if cmd_name:
        register(cmd_name, env)
    else:
        print("\nSkipping registration because the install failed. Re-run after fixing it.")
    print("\nDone. Restart Claude Code if registration succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())