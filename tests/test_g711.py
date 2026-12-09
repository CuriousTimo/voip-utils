"""Test G.711 conversion and codec negotiation."""

import struct

from voip_utils import g711
from voip_utils.codec import PCMA_CODEC, PCMU_CODEC
from voip_utils.sip import get_rtp_info

# Reference values from CPython's audioop (lin2ulaw, lin2alaw, ulaw2lin, alaw2lin)
_SAMPLES = [0, 1, -1, 100, -100, 1000, -1000, 8031, -8031, 32767, -32768]
_ULAW = bytes.fromhex("ffff7ef272ce4ea0208000")
_ALAW = bytes.fromhex("d5d555d353fa7a8a0aaa2a")
_CODES = bytes([0x00, 0x7F, 0x80, 0xFF, 0x55, 0xD5, 0x2A])
_ULAW_DECODED = [-32124, 0, 32124, 0, -716, 716, -5372]
_ALAW_DECODED = [-5504, -848, 5504, 848, -8, 8, -32256]


def _pcm(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _samples(pcm: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(pcm) // 2}h", pcm))


def test_ulaw_matches_reference() -> None:
    assert g711.encode(_pcm(_SAMPLES), is_alaw=False) == _ULAW
    assert _samples(g711.decode(_CODES, is_alaw=False)) == _ULAW_DECODED


def test_alaw_matches_reference() -> None:
    assert g711.encode(_pcm(_SAMPLES), is_alaw=True) == _ALAW
    assert _samples(g711.decode(_CODES, is_alaw=True)) == _ALAW_DECODED


def test_decoded_values_encode_to_the_same_byte() -> None:
    """Every G.711 byte survives a decode and encode, except mu-law's -0."""
    for is_alaw in (False, True):
        codes = bytes(range(256))
        round_trip = g711.encode(g711.decode(codes, is_alaw), is_alaw)
        changed = [code for code, back in zip(codes, round_trip) if code != back]
        # mu-law has two codes for zero, 0x7F (-0) decodes to 0 and encodes as 0xFF
        assert changed == ([] if is_alaw else [0x7F])


def _sdp(formats: str, *attributes: str) -> str:
    return "\r\n".join(
        ["v=0", "c=IN IP4 192.0.2.1", f"m=audio 5004 RTP/AVP {formats}", *attributes]
    )


def test_static_payload_types_need_no_rtpmap() -> None:
    assert get_rtp_info(_sdp("8 0")).codec == PCMA_CODEC
    assert get_rtp_info(_sdp("0 8")).codec == PCMU_CODEC


def test_g711_follows_the_offer_order() -> None:
    sdp = _sdp("9 8 0 101", "a=rtpmap:9 G722/8000", "a=rtpmap:101 telephone-event/8000")
    assert get_rtp_info(sdp).codec == PCMA_CODEC


def test_opus_only_offer_has_no_g711() -> None:
    rtp_info = get_rtp_info(_sdp("123 101", "a=rtpmap:123 opus/48000/2"))
    assert rtp_info.g711_codec is None
    assert rtp_info.codec is not None and rtp_info.codec.name == "opus"


def test_opus_is_preferred_over_g711() -> None:
    sdp = _sdp("0 107 8", "a=rtpmap:107 opus/48000/2")
    rtp_info = get_rtp_info(sdp)
    assert rtp_info.codec is not None and rtp_info.codec.payload_type == 107
    assert rtp_info.g711_codec == PCMU_CODEC
