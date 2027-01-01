import struct

from synthetic import make_runs, parity_rows

from keras_torch_parity import figures
from keras_torch_parity.stats import summarise

LIMIT_BYTES = 300 * 1024


def png_size(path):
    """Width and height from the IHDR chunk of a PNG file."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def check(path):
    assert path.exists()
    assert path.stat().st_size < LIMIT_BYTES
    width, height = png_size(path)
    assert width > 400 and height > 200


def test_the_three_figures_are_written_small_and_not_empty(tmp_path):
    runs = make_runs()
    check(figures.training_curves(runs, tmp_path / "curves.png"))
    check(figures.stage_finals(summarise(runs), tmp_path / "stages.png"))
    check(figures.parity_causes(parity_rows(), tmp_path / "causes.png"))


def test_a_figure_is_not_a_single_colour(tmp_path):
    path = figures.stage_finals(summarise(make_runs()), tmp_path / "stages.png")
    # A blank canvas compresses to a few hundred bytes; a drawn one does not.
    assert path.stat().st_size > 5_000
