from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

TARGET = Path("src/so101_nexus/mujoco/pick_and_place.py")

OLD_BLOCK = '''        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", dir=_SO101_DIR, delete=True) as f:
            f.write(xml_string)
            f.flush()
            self.model = mujoco.MjModel.from_xml_path(f.name)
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

            self.model = mujoco.MjModel.from_xml_path(temp_xml_path)

        finally:
            if temp_xml_path is not None:
                try:
                    Path(temp_xml_path).unlink(missing_ok=True)
                except PermissionError:
                    pass
'''


def ensure_path_import(text: str) -> str:
    if "from pathlib import Path" in text:
        return text

    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() == "import tempfile":
            newline = "\r\n" if line.endswith("\r\n") else "\n"
            lines.insert(i + 1, f"from pathlib import Path{newline}")
            return "".join(lines)

    raise RuntimeError("Could not locate 'import tempfile' in pick_and_place.py")


def main() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(f"Missing source file: {TARGET}")

    text = TARGET.read_text(encoding="utf-8")

    if "delete=False" in text and "Generated MuJoCo XML is empty" in text:
        print(f"[already fixed] {TARGET}")
        py_compile.compile(str(TARGET), doraise=True)
        print("SUCCESS: PickAndPlace MuJoCo environment is already Windows-safe.")
        return

    if OLD_BLOCK not in text:
        raise RuntimeError(
            "Expected PickAndPlace temporary-XML block was not found. "
            "No source changes were made."
        )

    backup = TARGET.with_name(TARGET.name + ".before_windows_temp_fix")
    if not backup.exists():
        shutil.copy2(TARGET, backup)
        print(f"[backup] {backup}")
    else:
        print(f"[backup exists] {backup}")

    text = ensure_path_import(text)
    text = text.replace(OLD_BLOCK, NEW_BLOCK, 1)

    # Validate the modified Python before writing it.
    compile(text, str(TARGET), "exec")

    TARGET.write_text(text, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)

    check = TARGET.read_text(encoding="utf-8")
    assert "delete=False" in check
    assert "Generated MuJoCo XML is empty" in check
    assert "from pathlib import Path" in check

    print(f"[fixed] {TARGET}")
    print("SUCCESS: PickAndPlace MuJoCo environment is Windows-safe.")


if __name__ == "__main__":
    main()
