import base64
import io

import numpy as np
import pytest
from PIL import Image

from amd_tokenlab import images

torch = pytest.importorskip("torch")


def decode(url):
    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def solid(b=1, h=32, w=48, c=3, value=(1.0, 0.5, 0.0)):
    t = torch.zeros((b, h, w, c), dtype=torch.float32)
    for i in range(min(c, len(value))):
        t[..., i] = value[i]
    return t


def test_bhwc_tensor_to_png_data_url():
    urls = images.image_to_data_urls(solid())
    assert len(urls) == 1
    img = decode(urls[0])
    assert img.format == "PNG"
    assert img.size == (48, 32)
    assert img.mode == "RGB"
    assert img.getpixel((5, 5)) == (255, 127, 0)


def test_batch_first_vs_each():
    batch = torch.cat([solid(value=(1, 0, 0)), solid(value=(0, 0, 1))])
    assert len(images.image_to_data_urls(batch, mode="first")) == 1
    each = images.image_to_data_urls(batch, mode="each")
    assert [decode(u).getpixel((0, 0)) for u in each] == [(255, 0, 0), (0, 0, 255)]


def test_each_mode_limit():
    big = torch.zeros((images.MAX_BATCH + 1, 4, 4, 3))
    with pytest.raises(ValueError):
        images.image_to_data_urls(big, mode="each")
    assert len(images.image_to_data_urls(big, mode="first")) == 1


def test_values_are_clamped():
    t = solid(value=(2.0, -1.0, 0.5))
    assert decode(images.image_to_data_urls(t)[0]).getpixel((0, 0)) == (255, 0, 127)


def test_rgba_and_grayscale_become_rgb():
    rgba = solid(c=4, value=(0, 1, 0, 0.2))
    assert decode(images.image_to_data_urls(rgba)[0]).getpixel((0, 0)) == (0, 255, 0)
    gray = solid(c=1, value=(0.5,))
    assert decode(images.image_to_data_urls(gray)[0]).getpixel((0, 0)) == (127, 127, 127)


def test_single_image_without_batch_dim_and_numpy():
    arr = np.ones((10, 20, 3), dtype=np.float32)
    assert decode(images.image_to_data_urls(arr)[0]).size == (20, 10)


def test_large_images_are_downscaled_keeping_aspect():
    t = torch.zeros((1, 1000, 4000, 3))
    img = decode(images.image_to_data_urls(t)[0])
    assert img.size == (images.MAX_SIDE, 384)


def test_bad_shapes():
    with pytest.raises(ValueError):
        images.image_to_data_urls(torch.zeros((0, 4, 4, 3)))
    with pytest.raises(ValueError):
        images.image_to_data_urls(torch.zeros((1, 1, 4, 4, 3)))
    with pytest.raises(ValueError):
        images.image_to_data_urls(torch.zeros((1, 4, 4, 2)))
