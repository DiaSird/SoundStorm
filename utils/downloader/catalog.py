"""Datasets that can be downloaded, with exact sizes and checksums.

To add a dataset, append a `Dataset` to `DATASETS`. Every file needs its exact
size in bytes (shown in the UI before downloading and used to detect
truncated files) and, when the publisher provides one, an MD5 checksum (used
to detect corrupted files).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FileEntry:
    """One downloadable archive."""

    name: str  # file name on the server, also the local file name
    size: int  # exact size in bytes
    md5: str | None = None
    description: str = ""
    default: bool = False  # pre-selected in the UI
    extract: bool = True  # unpack .tar.gz / .zip after the download
    # Folder of this subset's parquet shards in the Hugging Face mirror (None: not there).
    hf_dir: str | None = None


@dataclass(frozen=True)
class Dataset:
    """A dataset made of several archives served from mirrors."""

    key: str
    title: str
    license: str
    homepage: str
    description: str
    # Mirror name -> base URL ending with "/". The file name is appended.
    # "hf:<owner>/<repo>" is a Hugging Face dataset repo of parquet shards
    # (see hf.py); sizes for it come from the Hub, not from this catalog.
    mirrors: dict[str, str]
    files: tuple[FileEntry, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def file(self, name: str) -> FileEntry:
        for entry in self.files:
            if entry.name == name:
                return entry
        raise KeyError(name)


# LibriTTS-R (OpenSLR 141): LibriTTS restored with Miipher, 24 kHz, ~585 h.
# Sizes are the servers' Content-Length, checksums come from md5sum.txt.
LIBRITTS_R = Dataset(
    key="libritts_r",
    title="LibriTTS-R",
    license="CC BY 4.0",
    homepage="https://www.openslr.org/141/",
    description="Sound-quality restored LibriTTS: multi-speaker English read speech, 24 kHz, about 585 hours.",
    mirrors={
        # Parquet copy of the same audio, far faster than the OpenSLR servers
        # (which throttle each connection to about 0.2 MB/s).
        "Hugging Face (mythicinfinity/libritts_r)": "hf:mythicinfinity/libritts_r",
        "US (openslr.org)": "https://www.openslr.org/resources/141/",
        "EU (openslr.elda.org)": "https://openslr.elda.org/resources/141/",
        "CN (openslr.magicdatatech.com)": "https://openslr.magicdatatech.com/resources/141/",
    },
    files=(
        FileEntry(
            "train_clean_100.tar.gz",
            8_129_817_509,
            "6df668d8f5f33e70876bfa33862ad02b",
            "Training, clean (about 54 h)",
            default=True,
            hf_dir="data/train.clean.100",
        ),
        FileEntry(
            "train_clean_360.tar.gz",
            28_953_983_271,
            "382eb3e64394b3da6a559f864339b22c",
            "Training, clean (about 192 h)",
            default=True,
            hf_dir="data/train.clean.360",
        ),
        FileEntry(
            "train_other_500.tar.gz",
            46_843_185_428,
            "a37a8e9f4fe79d20601639bf23d1add8",
            "Training, more challenging speech (about 310 h)",
            hf_dir="data/train.other.500",
        ),
        FileEntry(
            "dev_clean.tar.gz",
            1_357_352_348,
            "2c1f5312914890634cc2d15783032ff3",
            "Development, clean (validation)",
            default=True,
            hf_dir="data/dev.clean",
        ),
        FileEntry(
            "dev_other.tar.gz",
            975_450_334,
            "62d3a80ad8a282b6f31b3904f0507e4f",
            "Development, more challenging speech",
            hf_dir="data/dev.other",
        ),
        FileEntry(
            "test_clean.tar.gz",
            1_294_768_623,
            "4d373d453eb96c0691e598061bbafab7",
            "Test, clean",
            hf_dir="data/test.clean",
        ),
        FileEntry(
            "test_other.tar.gz",
            1_011_954_678,
            "dbc0959d8bdb6d52200595cabc9995ae",
            "Test, more challenging speech",
            hf_dir="data/test.other",
        ),
        FileEntry(
            "doc.tar.gz", 318_318, "dad90f1b357625ce93d695b930977f7f", "Documents"
        ),
    ),
    notes=(
        "Archives unpack to <folder>/LibriTTS_R/<subset>/<speaker>/<chapter>/*.wav.",
        "Unpacked audio needs about as much space again as the archives.",
        "The Hugging Face mirror has no doc.tar.gz; its sizes are those of the parquet files.",
    ),
)

DATASETS: dict[str, Dataset] = {d.key: d for d in (LIBRITTS_R,)}
