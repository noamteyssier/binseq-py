import re
from pathlib import Path

import binseq


def test_readme(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tests").symlink_to(root / "tests", target_is_directory=True)
    namespace = {}
    for code in re.findall(
        r"```python\n(.*?)```", (root / "README.md").read_text(), re.S
    ):
        exec(code, namespace)
    assert binseq.read_cbq("sample.cbq").height == 100
    assert binseq.read_cbq("hits.cbq").height == 283
