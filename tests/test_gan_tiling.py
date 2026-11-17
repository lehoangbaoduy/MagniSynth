"""magnigan.tiling / magnigan.infer: tiled inference with context padding and
cosine-blended overlaps (GAN-FR48): equal to whole-image output, seam-free, memory
bounded by the tile size, with progress and cancel hooks (GAN-FR45)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from magnigan.infer import GenerationCancelled, upscale_image  # noqa: E402
from magnigan.models import RRDBNet  # noqa: E402
from magnigan.tiling import TileConfig, axis_tiles, tile_starts  # noqa: E402
from tests.gan_fixtures import texture  # noqa: E402


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return RRDBNet(scale=2, num_feat=8, num_block=1, num_grow_ch=4).eval()


def _whole(net, lr):
    x = torch.from_numpy(lr.astype(np.float32) / 255.0)[None, None]
    with torch.no_grad():
        y = net(x)[0, 0].clamp(0, 1).numpy()
    return np.rint(y * 255).astype(np.uint8)


def test_tiled_output_equals_whole_image_output(net):
    lr = texture((70, 90), 3)
    tiled = upscale_image(lr, net, 2, TileConfig(tile=32, overlap=8, context=24))
    assert tiled.shape == (140, 180) and tiled.dtype == np.uint8
    assert np.abs(tiled.astype(int) - _whole(net, lr).astype(int)).max() <= 1


def test_odd_sizes_work_for_the_unshuffling_x2_model(net):
    out = upscale_image(texture((71, 93), 4), net, 2, TileConfig(tile=32, overlap=8, context=8))
    assert out.shape == (142, 186)


@pytest.mark.parametrize("length, tile, overlap, scale", [(100, 32, 8, 1), (100, 32, 8, 2), (61, 32, 8, 4),
                                                      (20, 32, 8, 2), (64, 48, 16, 2), (33, 32, 8, 2),
                                                      (3840, 192, 24, 2), (1001, 192, 24, 4)])
def test_blend_weights_sum_to_one_everywhere(length, tile, overlap, scale):
    # the last tile is flush with the edge, so its overlap differs; ramps follow the actual overlap
    total = np.zeros(length * scale)
    for start, size, weights in axis_tiles(length, tile, overlap, scale):
        assert len(weights) == size * scale
        total[start * scale:(start + size) * scale] += weights
    np.testing.assert_allclose(total, 1.0, atol=1e-9)


def test_tile_starts_are_evenly_spaced_cover_the_image_and_end_flush():
    assert tile_starts(100, 32, 8) == [0, 23, 45, 68]
    assert tile_starts(61, 32, 8) == [0, 14, 29]   # round(14.5) == 14 (half to even)
    assert tile_starts(20, 32, 8) == [0]
    for length in range(33, 300, 7):
        starts = tile_starts(length, 32, 8)
        assert starts[0] == 0 and starts[-1] == length - 32
        assert all(b - a <= 32 - 8 for a, b in zip(starts, starts[1:]))   # every overlap >= 8


def test_each_model_call_sees_at_most_one_padded_tile(net):
    seen = []

    class Spy(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape[-2:]))
            return net(x)

    upscale_image(texture((70, 90), 5), Spy(), 2, TileConfig(tile=32, overlap=8, context=8))
    assert seen and max(max(s) for s in seen) <= 32 + 2 * 8 + 1


def test_progress_reports_every_tile_and_cancel_stops_early(net):
    events = []
    upscale_image(texture((70, 90), 6), net, 2, TileConfig(tile=32, overlap=8, context=8),
                  progress=lambda done, total: events.append((done, total)))
    total = events[-1][1]
    assert [d for d, _ in events] == list(range(1, total + 1))
    calls = []
    with pytest.raises(GenerationCancelled):
        upscale_image(texture((70, 90), 6), net, 2, TileConfig(tile=32, overlap=8, context=8),
                      progress=lambda d, t: calls.append(d), cancelled=lambda: len(calls) >= 2)
    assert len(calls) == 2


def test_tile_config_is_validated():
    with pytest.raises(ValueError):
        TileConfig(tile=16, overlap=16, context=0)

    with pytest.raises(ValueError):
        TileConfig(tile=32, overlap=8, context=-1)


def test_input_must_be_uint8_grayscale(net):
    with pytest.raises(ValueError):
        upscale_image(np.zeros((8, 8), np.float32), net, 2)
    with pytest.raises(ValueError):
        upscale_image(np.zeros((8, 8, 3), np.uint8), net, 2)


# ---- review M1: the x2 RRDBNet pixel-unshuffles by 2, so a tile cropped at an odd LR
# coordinate is processed on a different 2x2 grid phase (texture shifts, blend ghosting).

def test_crop_origins_are_multiples_of_the_grid():
    from magnigan.tiling import tiled_apply
    origins = []

    def fn(patch):
        return np.repeat(np.repeat(patch, 2, 0), 2, 1)

    image = np.arange(61 * 61, dtype=np.float32).reshape(61, 61)
    seen = []

    def recording(patch):
        seen.append(patch[0, 0])
        return fn(patch)

    tiled_apply(image, recording, 2, TileConfig(tile=32, overlap=8, context=3), grid=2)
    for value in seen:
        y, x = divmod(int(value), 61)
        origins.append((y, x))
    assert origins and all(y % 2 == 0 and x % 2 == 0 for y, x in origins)


def test_a_strong_x2_model_is_tiled_exactly_at_odd_tile_starts():
    torch.manual_seed(5)
    strong = RRDBNet(scale=2, num_feat=8, num_block=1, num_grow_ch=4).eval()
    with torch.no_grad():
        for p in strong.parameters():
            p.mul_(3.0)   # make it clearly non-linear, as the reviewer did
    lr = texture((126, 126), 10)          # even sides for the whole-image reference
    assert tile_starts(126, 64, 16) == [0, 31, 62]
    # crop origin 62 - 23 = 39 is odd: without grid snapping this differs by up to 255 (checked)
    tiled = upscale_image(lr, strong, 2, TileConfig(tile=64, overlap=16, context=23))
    assert np.abs(tiled.astype(int) - _whole(strong, lr).astype(int)).max() <= 1


# ---- review M2: blend zones of a middle tile must never intersect

@pytest.mark.parametrize("tile", range(3, 25))
def test_every_valid_overlap_sums_to_one(tile):
    for overlap in range(0, tile // 3 + 1):
        for length in range(1, 90):
            total = np.zeros(length * 2)
            for start, size, weights in axis_tiles(length, tile, overlap, 2):
                total[start * 2:(start + size) * 2] += weights
            np.testing.assert_allclose(total, 1.0, atol=1e-9, err_msg=f"{tile=} {overlap=} {length=}")


def test_an_overlap_above_a_third_of_the_tile_is_refused():
    with pytest.raises(ValueError):
        TileConfig(tile=8, overlap=3, context=0)


def test_scale_mismatch_is_a_clear_error(net):
    with pytest.raises(ValueError, match="scale"):
        upscale_image(texture((16, 16), 1), net, 4)


def test_tiled_x4_and_compact_models_match_whole_image_output():
    from magnigan.models import SRVGGNetCompact
    torch.manual_seed(6)
    for model in (RRDBNet(scale=4, num_feat=8, num_block=1, num_grow_ch=4).eval(),
                  SRVGGNetCompact(num_feat=8, num_conv=2, upscale=4).eval()):
        lr = texture((45, 53), 11)
        tiled = upscale_image(lr, model, 4, TileConfig(tile=24, overlap=8, context=24))
        assert np.abs(tiled.astype(int) - _whole(model, lr).astype(int)).max() <= 1
