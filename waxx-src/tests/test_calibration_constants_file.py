"""waxx.calibration.constants_file: module-level constants are edited in place, or the file is left alone."""
import pytest

from waxx.calibration.constants_file import read_literals, write_constants

NAMES = ("a", "b")


@pytest.fixture(params=["\n", "\r\n"])
def path(tmp_path, request):
    p = tmp_path / "cal.py"
    p.write_bytes(request.param.join(["# a = 0.5", "a = 1.0 #1", "x = 3", "b = -2.0", ""]).encode())
    return p


def test_old_lines_are_kept_as_comments_and_newlines_are_kept(path):
    eol = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    rep = write_constants(path, NAMES, lambda found: {"a": ("1.5", "#2"), "b": ("-2.5", "#2")})
    assert rep["written"], rep["reason"]
    assert path.read_bytes().decode().split(eol) == ["# a = 0.5", "# a = 1.0 #1", "a = 1.5 #2", "x = 3", "# b = -2.0",
                                                     "b = -2.5 #2", ""]
    assert rep["old_lines"] == ["a = 1.0 #1", "b = -2.0"] and rep["new_lines"] == ["a = 1.5 #2", "b = -2.5 #2"]


def test_refusals_leave_the_file_alone(path):
    before = path.read_bytes()
    new = {"a": ("1.5", "#2"), "b": ("-2.5", "#2")}
    assert write_constants(path, NAMES, lambda f: new, dry_run=True)["reason"] == "dry run"
    assert write_constants(path, NAMES, lambda f: new, check=lambda vals: "no")["reason"] == "no"
    rep = write_constants(path, ("a", "missing"), lambda f: new)
    assert not rep["written"] and "0 active 'missing" in rep["reason"]
    assert path.read_bytes() == before


def test_two_active_lines_are_refused():
    with pytest.raises(ValueError, match="2 active 'a"):
        read_literals("a = 1\na = 2\n", ("a",))
