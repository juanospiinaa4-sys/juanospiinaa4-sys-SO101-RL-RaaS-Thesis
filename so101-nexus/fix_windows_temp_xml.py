from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

TARGETS = [
    Path("src/so101_nexus/warp/look_at_env.py"),
    Path("src/so101_nexus/warp/move_env.py"),
]

OLD_BLOCK = '''        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", dir=_SO101_DIR, delete=True) as f:
            f.write(xml_string)
            f.flush()
            mjm = mujoco.MjModel.from_xml_path(f.name)
'''

NEW_BLOCK = '''        temp_xml_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".xml",
                dir=_SO101_DIR,
                delete=False,
                encoding="utf-8",
            ) as f:
                f.write(xml_string)
                f.flush()
                temp_xml_path = f.name

            xml_size = Path(temp_xml_path).stat().st_size
            if xml_size == 0:
                raise RuntimeError(
                    f"Generated MuJoCo XML is empty: {temp_xml_path}"
                )

            mjm = mujoco.MjModel.from_xml_path(temp_xml_path)

        finally:
            if temp_xml_path is not None:
                try:
                    Path(temp_xml_path).unlink(missing_ok=True)
                except PermissionError:
                    pass
'''


def ensure_path_import(text: str, path: Path) -> str:
    if "from pathlib import Path" in text:
        return text

    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() == "import tempfile":
            newline = "\r\n" if line.endswith("\r\n") else "\n"
            lines.insert(i + 1, f"from pathlib import Path{newline}")
            return "".join(lines)

    raise RuntimeError(f"Could not locate 'import tempfile' in {path}")


def patch_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    text = path.read_text(encoding="utf-8")

    if "delete=False" in text and "Generated MuJoCo XML is empty" in text:
        print(f"[already fixed] {path}")
        py_compile.compile(str(path), doraise=True)
        return

    if OLD_BLOCK not in text:
        raise RuntimeError(
            f"Expected temporary-XML block was not found in {path}. "
            "The file may differ from the expected SO101-Nexus version."
        )

    backup = path.with_name(path.name + ".before_windows_temp_fix")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[backup] {backup}")
    else:
        print(f"[backup exists] {backup}")

    text = ensure_path_import(text, path)
    text = text.replace(OLD_BLOCK, NEW_BLOCK, 1)

    path.write_text(text, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)

    check = path.read_text(encoding="utf-8")
    assert "delete=False" in check
    assert "Generated MuJoCo XML is empty" in check
    assert "from pathlib import Path" in check

    print(f"[fixed] {path}")


def main() -> None:
    print("Applying Windows-safe MuJoCo temporary XML fix (v2)...")
    for target in TARGETS:
        patch_file(target)
    print("SUCCESS: LookAt and Move environment files are Windows-safe.")


if __name__ == "__main__":
    main()
