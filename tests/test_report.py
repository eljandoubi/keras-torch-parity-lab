import re
from pathlib import Path

import pytest

from keras_torch_parity.tables import all_tables

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
TABLES = all_tables(ROOT / "results")


def results_section(text: str) -> str:
    start = text.index("\n## Results\n")
    return text[start : text.index("\n## ", start + 1)]


@pytest.mark.parametrize("name", list(TABLES))
def test_the_readme_holds_the_text_that_report_py_prints(name):
    assert TABLES[name] in README


def test_the_results_section_has_no_number_of_its_own():
    text = results_section(README)
    for generated in sorted(TABLES.values(), key=len, reverse=True):
        text = text.replace(generated, "")
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\b(?:[KPD]\d+|KC)\b", "", text)
    assert not re.search(r"\d", text), re.findall(r".{25}\d.{25}", text)[:5]


def test_the_results_section_opens_with_the_headline_sentences():
    text = results_section(README).split("\n", 2)[2].lstrip("\n")
    lead = " ".join(TABLES[f"headline_{n}"] for n in (1, 2, 3))
    assert text.startswith(lead)
