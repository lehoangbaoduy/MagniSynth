"""The hosted deployment's settings for the upload feature (upload_features_PRD
§9.1-9.3, phase 6): the start command must give the app its cache and trash
folders on the volume, outside the data root, and new volumes must be 10 GB."""
import re
import shlex
from pathlib import Path

from magniprep.upload_config import ensure_outside_data_root

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


def _start_command() -> list[str]:
    dockerfile = (DEPLOY / "Dockerfile").read_text()
    cmd = re.search(r'^CMD \["sh", "-c", "(.*)"\]\s*$', dockerfile, re.M).group(1)
    return shlex.split(cmd.replace('\\"', '"'))


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_the_app_keeps_its_cache_and_trash_on_the_volume_outside_the_data_root():
    args = _start_command()
    cache, trash = _flag(args, "--cache-root"), _flag(args, "--trash-root")
    assert (cache, trash) == ("/data/cache", "/data/trash")
    # the image runs from /data with the data root "magnification images"
    ensure_outside_data_root(Path("/data/magnification images"), cache_root=Path(cache), trash_root=Path(trash))


def test_the_start_command_is_still_hosted_and_unchanged_otherwise():
    args = _start_command()
    assert args[:6] == ["exec", "python", "-m", "magniprep.review_app", "output", "magnification images"]
    assert _flag(args, "--client-ip-header") == "Fly-Client-IP"


def test_new_volumes_are_created_with_room_for_uploads():
    assert re.search(r'^\s*initial_size\s*=\s*"10gb"', (DEPLOY / "fly.toml").read_text(), re.M)
