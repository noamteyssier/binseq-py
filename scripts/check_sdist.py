"""Build both wheel paths from clean checkouts, then test the sdist wheel."""

from os import environ
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def wheel(source, out):
    run(
        [
            "maturin",
            "build",
            "--release",
            "--locked",
            "-i",
            sys.executable,
            "--out",
            out,
        ],
        cwd=source,
        check=True,
    )
    (path,) = out.glob("*.whl")
    return path


def check(temp):
    direct = wheel(ROOT, temp / "direct")
    run(["maturin", "sdist", "--out", temp], cwd=ROOT, check=True)
    (archive,) = temp.glob("*.tar.gz")
    run(["tar", "-xzf", archive, "-C", temp], check=True)
    (source,) = temp.glob("binseq-*/pyproject.toml")
    rebuilt = wheel(source.parent, temp / "rebuilt")

    with ZipFile(direct) as original, ZipFile(rebuilt) as candidate:
        difference = set(original.namelist()) ^ set(candidate.namelist())
        if difference:
            raise ValueError(f"wheel contents differ: {sorted(difference)}")
        for name in original.namelist():
            if name.endswith(".py") and original.read(name) != candidate.read(name):
                raise ValueError(f"Python source differs in {name}")

    # Do not replace an editable install in the active development environment.
    target = temp / "installed"
    run(
        [
            "uv",
            "pip",
            "install",
            "--offline",
            "--python",
            sys.executable,
            "--no-deps",
            "--target",
            target,
            rebuilt,
        ],
        check=True,
    )
    env = dict(environ, PYTHONPATH=str(target))
    run([sys.executable, "-m", "pytest", ROOT / "tests"], cwd=temp, env=env, check=True)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
