"""Property-based fuzzing (Hypothesis) of everything that turns client text into a file-system path
or a byte count: object and file names, trash inner paths, Content-Length parsing, body streaming."""
import io
from datetime import datetime, timezone
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from magniprep.object_names import InvalidNameError, validate_file_name, validate_object_name
from magniprep.object_trash import move_to_trash
from magniprep.upload_config import UploadConfig
from magniprep.uploads import UploadError, check_length, receive

SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
NAMEISH = st.text(alphabet=st.characters(codec="utf-8"), max_size=130) | st.sampled_from(
    ["..", ".", "a/../b", "/etc", "CON", "x.bmp:Zone.Identifier", "a\x00b", " a", "a ", "..\\x"])


@SETTINGS
@given(NAMEISH)
def test_an_accepted_object_name_is_one_plain_folder(tmp_path_factory, name):
    root = tmp_path_factory.mktemp("root").resolve()
    try:
        validate_object_name(name)
    except InvalidNameError:
        return
    assert "/" not in name and "\\" not in name and "\x00" not in name and name not in (".", "..")
    assert (root / name).resolve().parent == root


@SETTINGS
@given(NAMEISH)
def test_an_accepted_file_name_is_a_bare_image_name(name):
    try:
        validate_file_name(name)
    except InvalidNameError:
        return
    assert Path(name).name == name and Path(name).suffix.lower() in {".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}


@SETTINGS
@given(st.text(max_size=60))
def test_trash_inner_paths_never_escape_the_trash(tmp_path_factory, inner):
    base = tmp_path_factory.mktemp("t")
    src = base / "src.bmp"
    src.write_bytes(b"x")
    trash = (base / "trash").resolve()
    try:
        dest = move_to_trash(trash, "Obj", src, inner, datetime(2026, 1, 1, tzinfo=timezone.utc))
    except (ValueError, OSError):
        return
    assert dest.resolve().is_relative_to(trash)


@SETTINGS
@given(st.one_of(st.none(), st.text(max_size=30)))
def test_content_length_parsing_is_total(raw):
    try:
        value = check_length(raw, UploadConfig())
    except UploadError as e:
        assert e.status in (400, 413)
        return
    assert 1 <= value <= UploadConfig().max_upload_bytes


@SETTINGS
@given(st.binary(max_size=2048), st.integers(min_value=1, max_value=4096))
def test_streaming_writes_exactly_the_declared_bytes_or_nothing(tmp_path_factory, data, length):
    incoming = tmp_path_factory.mktemp("in")
    try:
        result = receive(io.BytesIO(data), length, incoming)
    except UploadError as e:
        assert e.status == 400 and not any(incoming.iterdir())
        return
    assert result.size_bytes == length and result.path.read_bytes() == data[:length]
