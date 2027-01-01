import hashlib
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
# sha256 of the text from "## Protocol" up to "## Protocol changes", as committed
# first (702f3b8) and as amended once before any P3 run (see Protocol changes).
FIRST_PROTOCOL = "f1776765e8f98fecf8fabfa6d7501560ff64d8a0ea63b635d551ff9e3e0610d5"
CURRENT_PROTOCOL = "bf3bcec1d53faa4557997dc5372f990a020a3b15a0b4a2ae36a2eb876d75aff8"


def protocol_section(text: str) -> str:
    return text[text.index("\n## Protocol\n") : text.index("\n## Protocol changes\n")]


def test_the_protocol_is_the_amended_text_on_record():
    section = protocol_section(README.read_text())
    assert hashlib.sha256(section.encode()).hexdigest() == CURRENT_PROTOCOL


def test_the_amendment_is_listed_under_protocol_changes():
    assert CURRENT_PROTOCOL != FIRST_PROTOCOL
    changes = README.read_text().split("\n## Protocol changes\n")[1]
    assert not changes.lstrip().startswith("None")
    assert "K7" in changes and "D20" in changes
