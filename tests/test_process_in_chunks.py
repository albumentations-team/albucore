import numpy as np
import pytest

from albucore.utils import MAX_OPENCV_WORKING_CHANNELS, maybe_process_in_chunks


@pytest.mark.parametrize("extra_channels", [1, 2, 3, 4])
@pytest.mark.parametrize("keeps_channel_axis", [True, False])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_every_remainder_is_processed(extra_channels: int, keeps_channel_axis: bool, dtype: type) -> None:
    channels = MAX_OPENCV_WORKING_CHANNELS + extra_channels
    values = np.arange(6 * 5 * channels, dtype=np.uint32).astype(np.uint8)
    image = values.astype(dtype).reshape(6, 5, channels)

    def invert(chunk: np.ndarray) -> np.ndarray:
        result = 255 - chunk
        # OpenCV drops the channel axis of a single-channel result.
        return result if keeps_channel_axis or result.shape[-1] > 1 else result[..., 0]

    result = maybe_process_in_chunks(invert)(image)

    assert result.dtype == dtype
    np.testing.assert_array_equal(result, 255 - image)
