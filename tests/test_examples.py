import doctest
import re
from pathlib import Path

import binseq
import binseq._expr
import binseq._features
import binseq._grep


def test_readme(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tests").symlink_to(root / "tests", target_is_directory=True)
    for text in ((root / "README.md").read_text(), binseq.__doc__ or ""):
        namespace = {}
        for code in re.findall(r"```python\n(.*?)```", text, re.S):
            exec(code, namespace)
    assert binseq.read_cbq("sample.cbq").height == 100
    assert binseq.read_cbq("hits.cbq").height == 283


def test_docstrings(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    for module in (binseq, binseq._expr, binseq._features, binseq._grep, binseq._write):
        result = doctest.testmod(module, extraglobs=vars(binseq))
        assert result.attempted and not result.failed, module.__name__
