from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

TARGETS = [
    Path("src/so101_nexus/mujoco/look_at_env.py"),
    Path("src/so101_nexus/mujoco/move_env.py"),
    Path("src/so101_nexus/mujoco/pick_env.py"),
]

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


def add_path_import(text: str, source: Path) -> str:
    if "from pathlib import Path" in text:
        return text

    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.strip() == "import tempfile":
            newline = "\r\n" if line.endswith("\r\n") else "\n"
            lines.insert(index + 1, f"from pathlib import Path{newline}")
            return "".join(lines)

    raise RuntimeError(f"Could not locate 'import tempfile' in {source}")


def patch(source: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Missing file: {source}")

    text = source.read_text(encoding="utf-8")

    if "delete=False" in text and "Generated MuJoCo XML is empty" in text:
        print(f"[already fixed] {source}")
        py_compile.compile(str(source), doraise=True)
        return

    if OLD_BLOCK not in text:
        raise RuntimeError(
            f"Expected temporary XML block was not found in {source}. "
            "No changes were made to that file."
        )

    backup = source.with_name(source.name + ".before_windows_temp_fix")
    if backup.exists():
        print(f"[backup exists] {backup}")
    else:
        shutil.copy2(source, backup)
        print(f"[backup] {backup}")

    text = add_path_import(text, source)
    text = text.replace(OLD_BLOCK, NEW_BLOCK, 1)

    source.write_text(text, encoding="utf-8")
    py_compile.compile(str(source), doraise=True)

    check = source.read_text(encoding="utf-8")
    if "delete=False" not in check:
        raise RuntimeError(f"Verification failed for {source}: delete=False missing")
    if "Generated MuJoCo XML is empty" not in check:
        raise RuntimeError(f"Verification failed for {source}: size guard missing")

    print(f"[fixed] {source}")


def main() -> None:
    print("Applying Windows-safe temp-XML fix to MuJoCo inference environments...")
    for source in TARGETS:
        patch(source)
    print("SUCCESS: MuJoCo LookAt, Move, and Pick/PickLift are Windows-safe.")


if __name__ == "__main__":
    main()
