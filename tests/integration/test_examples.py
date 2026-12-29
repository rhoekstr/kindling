"""The programs in examples/ and the code in the README run as written."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

from kindling._native import CORE_AVAILABLE

pytestmark = pytest.mark.skipif(not CORE_AVAILABLE, reason="native extension not built")

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


def test_there_are_examples():
    assert EXAMPLES


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(path, capsys):
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out.strip()


def test_comparison_example_tells_the_two_lists_apart(capsys):
    # The made-up shoppers have tastes, so a working comparison must notice.
    result = runpy.run_path(str(ROOT / "examples" / "compare_with_best_sellers.py"))
    assert result["ours"] - result["theirs"] > result["margin"]
    # Neither list may repeat something the person already had.
    owned = result["past"].groupby("entity_id")["item_id"].agg(set)
    for lists in (result["kindling"], result["popular"]):
        assert not any(owned[person] & set(items) for person, items in lists.items())


def test_readme_code_runs(tmp_path, monkeypatch, capsys):
    """Top to bottom in one session, as a reader pasting it would."""
    monkeypatch.chdir(tmp_path)  # the serving block writes artifact/
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", readme, flags=re.MULTILINE | re.DOTALL)
    assert len(blocks) >= 3
    session: dict[str, object] = {}
    for i, block in enumerate(blocks):
        exec(compile(block, f"README python block {i + 1}", "exec"), session)
    assert capsys.readouterr().out.startswith("filters")
