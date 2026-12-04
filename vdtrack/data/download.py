"""Download and unpack the VisDrone subsets used by this project.

File ids come from the links in github.com/VisDrone/VisDrone-Dataset.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

DRIVE_IDS = {
    "det-train": "1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn",
    "det-val": "1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59",
    "mot-train": "1-qX2d-P1Xr64ke6nTdlm33om1VxCUTSh",  # only needed for the ReID model
    "mot-val": "1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu",
    "mot-testdev": "14z8Acxopj1d86-qhsF1NwS4Bv3KYa4Wu",
}

FOLDER_NAMES = {
    "det-train": "VisDrone2019-DET-train",
    "det-val": "VisDrone2019-DET-val",
    "mot-train": "VisDrone2019-MOT-train",
    "mot-val": "VisDrone2019-MOT-val",
    "mot-testdev": "VisDrone2019-MOT-test-dev",
}


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.namelist():
            if not (destination / member).resolve().is_relative_to(destination):
                raise ValueError(f"Unsafe path in {archive.name}: {member}")
        handle.extractall(destination)


def download(subsets: list[str], data_dir: str | Path = "data") -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for subset in subsets:
        target = data_dir / FOLDER_NAMES[subset]
        if target.is_dir():
            print(f"{subset}: already present at {target}")
            continue
        archive = data_dir / f"{FOLDER_NAMES[subset]}.zip"
        if not archive.is_file():
            import gdown

            url = f"https://drive.google.com/uc?id={DRIVE_IDS[subset]}"
            if gdown.download(url, str(archive), quiet=False) is None:
                raise RuntimeError(
                    f"Download of {subset} failed (Google Drive quota is a common cause). "
                    f"Fetch it manually from the VisDrone repository and save it as {archive}."
                )
        print(f"{subset}: extracting {archive.name}")
        safe_extract(archive, data_dir)
        if not target.is_dir():
            raise RuntimeError(f"Expected {target} after extracting; check the archive layout.")
