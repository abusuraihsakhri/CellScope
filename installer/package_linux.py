"""Package the x86-64 Linux build as a Debian 2.0 archive on any build host."""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def archive(files: dict[str, tuple[bytes, int]]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:xz", format=tarfile.USTAR_FORMAT, preset=3) as tar:
        # dpkg unpacks members in order and requires parent directories first.
        directories = {parent for name in files for parent in PurePosixPath(name).parents}
        for directory in sorted(directories, key=lambda p: (len(p.parts), str(p))):
            if directory == PurePosixPath("."):
                continue
            info = tarfile.TarInfo(f"./{directory}/")
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.uname = info.gname = "root"
            tar.addfile(info)
        for path, (content, mode) in files.items():
            info = tarfile.TarInfo("./" + path)
            info.size = len(content)
            info.mode = mode
            info.uname = info.gname = "root"
            tar.addfile(info, io.BytesIO(content))
    return out.getvalue()


def member(name: str, data: bytes) -> bytes:
    header = f"{name:<16}{0:<12}{0:<6}{0:<6}{'100644':<8}{len(data):<10}`\n"
    assert len(header) == 60
    return header.encode("ascii") + data + (b"\n" if len(data) % 2 else b"")


def package(binary: Path, licenses: Path, output: Path) -> None:
    version = re.search(r'^version = "(\d+\.\d+\.\d+)"', (ROOT / "Cargo.toml").read_text(), re.M)
    if not version:
        raise ValueError("Expected a numeric Cargo package version")
    exe = binary.read_bytes()
    if exe[:6] != b"\x7fELF\x02\x01" or exe[18:20] != b"\x3e\x00":
        raise ValueError("Expected a Linux x86-64 ELF executable")
    notices = licenses.read_bytes()
    if len(notices) < 10000:
        raise ValueError("Incomplete third-party license report")
    desktop = b"""[Desktop Entry]
Type=Application
Name=CellScope
Comment=Explore single-cell H5AD and Zarr datasets
TryExec=cellscope
Exec=cellscope %f
Icon=cellscope
Terminal=false
Categories=Science;Biology;DataVisualization;
"""
    files = {
        "usr/bin/cellscope": (exe, 0o755),
        "usr/share/applications/cellscope.desktop": (desktop, 0o644),
        "usr/share/icons/hicolor/128x128/apps/cellscope.png": ((ROOT / "site/cellscope.png").read_bytes(), 0o644),
        "usr/share/doc/cellscope/THIRD_PARTY_LICENSES.html": (notices, 0o644),
        "usr/share/doc/cellscope/Credits.txt": ((ROOT / "Resources/Credits.txt").read_bytes(), 0o644),
        "usr/share/doc/cellscope/README.md": ((ROOT / "README.md").read_bytes(), 0o644),
    }
    control = f"""Package: cellscope
Version: {version[1]}
Architecture: amd64
Section: science
Priority: optional
Maintainer: CellScope maintainers <abusuraihsakhri@users.noreply.github.com>
Homepage: https://github.com/abusuraihsakhri/CellScope
Installed-Size: {sum((len(v[0]) + 1023) // 1024 for v in files.values())}
Depends: libc6 (>= 2.35), libgcc-s1, libssl3 | libssl3t64, ca-certificates, libxkbcommon0, libwayland-client0, libx11-6, libxcb1, libvulkan1, libxkbcommon-x11-0, libx11-xcb1, libxcursor1, libxi6, libxrandr2, libxinerama1, libxfixes3, libxext6, libxrender1, libegl1
Recommends: xdg-desktop-portal, xdg-utils
Description: Desktop viewer for single-cell expression data
 Explore H5AD and Zarr datasets and export plots and cell selections.
"""
    deb = b"!<arch>\n" + member("debian-binary", b"2.0\n")
    deb += member("control.tar.xz", archive({"control": (control.encode(), 0o644)}))
    deb += member("data.tar.xz", archive(files))
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "CellScope-linux-amd64.deb"
    dest.write_bytes(deb)
    dest.with_suffix(".deb.sha256").write_text(f"{hashlib.sha256(deb).hexdigest()}  {dest.name}\n", encoding="ascii", newline="\n")
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("licenses", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    package(args.binary, args.licenses, args.output)
