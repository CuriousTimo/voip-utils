"""Audio codecs that can be negotiated for a call."""

from dataclasses import dataclass
from typing import Optional

from .const import OPUS_PAYLOAD_TYPE

OPUS = "opus"
PCMU = "PCMU"
PCMA = "PCMA"

# Static payload types from RFC 3551, which need no rtpmap line in SDP
_STATIC_PAYLOAD_TYPES = {0: PCMU, 8: PCMA}
_G711_CODECS = (PCMU, PCMA)


@dataclass(frozen=True)
class RtpCodec:
    """An audio codec with the RTP payload type it uses in a call."""

    name: str
    payload_type: int
    clock_rate: int
    channels: int = 1

    @property
    def rtpmap(self) -> str:
        """Value of the SDP a=rtpmap attribute for this codec."""
        encoding = f"{self.payload_type} {self.name}/{self.clock_rate}"
        if self.channels > 1:
            encoding += f"/{self.channels}"
        return encoding

    @property
    def is_g711(self) -> bool:
        """True for PCMU and PCMA."""
        return self.name in _G711_CODECS


def opus_codec(payload_type: int = OPUS_PAYLOAD_TYPE) -> RtpCodec:
    """Opus as used by voip-utils: 48 kHz stereo."""
    return RtpCodec(OPUS, payload_type, 48000, 2)


PCMU_CODEC = RtpCodec(PCMU, 0, 8000)
PCMA_CODEC = RtpCodec(PCMA, 8, 8000)


def get_g711_codec(formats: list[int], encodings: dict[int, str]) -> Optional[RtpCodec]:
    """Return the G.711 codec listed first in an m=audio line, if any.

    formats are the payload types of the m=audio line, in order. encodings
    maps payload types to the encoding name of their rtpmap line. Payload
    types 0 and 8 are static (RFC 3551) and need no rtpmap line.
    """
    for payload_type in formats:
        name = encodings.get(payload_type, _STATIC_PAYLOAD_TYPES.get(payload_type, ""))
        if name.upper() == PCMU:
            return RtpCodec(PCMU, payload_type, 8000)
        if name.upper() == PCMA:
            return RtpCodec(PCMA, payload_type, 8000)

    return None
