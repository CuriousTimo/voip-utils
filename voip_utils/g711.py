"""G.711 mu-law (PCMU) and A-law (PCMA) conversion for 16-bit linear audio.

Pure Python, so it works without the audioop module that Python 3.13 removed.
Follows the reference implementation in ITU-T G.191 (g711.c).
"""

import struct
import sys
from array import array
from functools import lru_cache

_ULAW_BIAS = 0x84
_ULAW_CLIP = 8159  # in 14-bit samples
_ALAW_SEGMENT_ENDS = (0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF)


def linear_to_ulaw(sample: int) -> int:
    """Encode one signed 16-bit sample as a mu-law byte."""
    pcm = sample >> 2  # mu-law works on 14-bit samples
    if pcm < 0:
        pcm = -pcm
        mask = 0x7F
    else:
        mask = 0xFF
    pcm = min(pcm, _ULAW_CLIP) + (_ULAW_BIAS >> 2)

    for segment in range(8):
        if pcm < (0x40 << segment):
            return ((segment << 4) | ((pcm >> (segment + 1)) & 0x0F)) ^ mask

    return 0x7F ^ mask


def ulaw_to_linear(value: int) -> int:
    """Decode one mu-law byte to a signed 16-bit sample."""
    value = ~value & 0xFF
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    magnitude = (((mantissa << 3) + _ULAW_BIAS) << exponent) - _ULAW_BIAS
    return -magnitude if value & 0x80 else magnitude


def linear_to_alaw(sample: int) -> int:
    """Encode one signed 16-bit sample as an A-law byte."""
    pcm = sample >> 3  # A-law works on 13-bit samples
    if pcm >= 0:
        mask = 0xD5
    else:
        mask = 0x55
        pcm = -pcm - 1

    for segment, segment_end in enumerate(_ALAW_SEGMENT_ENDS):
        if pcm <= segment_end:
            break
    else:
        return 0x7F ^ mask

    shift = 1 if segment < 2 else segment
    return ((segment << 4) | ((pcm >> shift) & 0x0F)) ^ mask


def alaw_to_linear(value: int) -> int:
    """Decode one A-law byte to a signed 16-bit sample."""
    value ^= 0x55
    magnitude = (value & 0x0F) << 4
    segment = (value & 0x70) >> 4
    if segment == 0:
        magnitude += 8
    else:
        magnitude = (magnitude + 0x108) << (segment - 1)
    return magnitude if value & 0x80 else -magnitude


@lru_cache(maxsize=None)
def _decode_table(is_alaw: bool) -> tuple[bytes, ...]:
    to_linear = alaw_to_linear if is_alaw else ulaw_to_linear
    return tuple(struct.pack("<h", to_linear(value)) for value in range(256))


@lru_cache(maxsize=None)
def _encode_table(is_alaw: bool) -> bytes:
    # Indexed by the 16-bit sample read as unsigned
    from_linear = linear_to_alaw if is_alaw else linear_to_ulaw
    return bytes(
        from_linear(value - 65536 if value > 32767 else value) for value in range(65536)
    )


def decode(payload: bytes, is_alaw: bool) -> bytes:
    """Decode G.711 bytes to 16-bit little-endian linear audio."""
    return b"".join(map(_decode_table(is_alaw).__getitem__, payload))


def encode(audio: bytes, is_alaw: bool) -> bytes:
    """Encode 16-bit little-endian linear audio as G.711 bytes."""
    samples = array("H", audio)
    if sys.byteorder == "big":
        samples.byteswap()
    return bytes(map(_encode_table(is_alaw).__getitem__, samples))
