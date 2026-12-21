"""Build WheresMyBrick.exe (one file, no console) with PyInstaller.

    .venv\\Scripts\\python -m pip install -r requirements.txt pyinstaller
    .venv\\Scripts\\python build_exe.py

The result is dist\\WheresMyBrick.exe. It needs no Python on the target PC.
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
NAME = "WheresMyBrick"


def make_icon(path):
    """The yellow brick logo as a multi-size .ico."""
    sys.path.insert(0, HERE)
    from app import brick_image
    sizes = [16, 24, 32, 48, 64, 128, 256]
    brick_image(256).save(path, sizes=[(s, s) for s in sizes])


def version_file(path):
    import settings
    v = tuple(int(x) for x in settings.VERSION.split(".")) + (0,)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={v}, prodvers={v}, mask=0x3f, flags=0x0, OS=0x40004,
                    fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('FileDescription', "Where's My Brick? - find pieces in LEGO instruction manuals"),
      StringStruct('FileVersion', '{settings.VERSION}'),
      StringStruct('ProductName', "Where's My Brick?"),
      StringStruct('ProductVersion', '{settings.VERSION}'),
      StringStruct('OriginalFilename', '{NAME}.exe'),
      StringStruct('LegalCopyright', 'MIT License. LEGO is a trademark of the LEGO Group.')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""")


def main():
    os.makedirs(BUILD, exist_ok=True)
    icon = os.path.join(BUILD, "icon.ico")
    ver = os.path.join(BUILD, "version.txt")
    make_icon(icon)
    version_file(ver)
    cmd = [
        sys.executable, "-m", "PyInstaller", "app.py",
        "--name", NAME,
        "--onefile", "--windowed", "--noconfirm", "--clean",
        "--icon", icon,
        "--version-file", ver,
        "--collect-data", "sv_ttk",          # the theme's .tcl files and images
        "--distpath", os.path.join(HERE, "dist"),
        "--workpath", BUILD,
        "--specpath", BUILD,
        # big packages the app doesn't use
        "--exclude-module", "matplotlib", "--exclude-module", "scipy",
        "--exclude-module", "pandas", "--exclude-module", "IPython",
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd, cwd=HERE)
    exe = os.path.join(HERE, "dist", NAME + ".exe")
    print(f"\nBuilt {exe} ({os.path.getsize(exe) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
