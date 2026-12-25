"""Protocol-level tests for persistent scrcpy video capture."""
import struct
import pytest
from hcr_ai.video import (parse_packet_header, parse_session_packet,
                         merge_h264_config_packet, MAX_PACKET_SIZE)


def test_parse_h264_media_packet_header():
    pts = 1234567
    flags = (1 << 61) | pts
    is_session, actual_flags, size = parse_packet_header(struct.pack(">QI", flags, 4096))
    assert not is_session and actual_flags == flags and size == 4096


def test_parse_session_packet_header():
    header = bytes([0x80]) + bytes(3) + struct.pack(">II", 1920, 1080)
    is_session, flags, size = parse_packet_header(header)
    assert is_session and flags == 0 and size == 0
    assert struct.unpack(">II", header[4:12]) == (1920, 1080)


@pytest.mark.parametrize("size", [0, MAX_PACKET_SIZE + 1, 0xFFFFFFFF])
def test_reject_invalid_packet_size(size):
    with pytest.raises(ValueError):
        parse_packet_header(struct.pack(">QI", 123, size))


def test_reject_wrong_header_length():
    with pytest.raises(ValueError):
        parse_packet_header(b"short")


def test_keyboard_state_history_aligns_frames_to_last_prior_event():
    import threading
    from collections import deque
    from hcr_ai.listener import PcKeyListener

    listener = object.__new__(PcKeyListener)
    listener._state_lock = threading.Lock()
    listener._state_history = deque([
        (100, False, False),
        (200, True, False),
        (300, True, True),
        (400, False, True),
    ], maxlen=16)
    assert listener.state_at(199) == (False, False)
    assert listener.state_at(250) == (True, False)
    assert listener.state_at(350) == (True, True)
    assert listener.state_at(450) == (False, True)


def test_parse_scrcpy_41_session_packet_dimensions():
    header = struct.pack(">III", 0x80000000, 1280, 720)
    assert parse_session_packet(header) == (1280, 720)


def test_reject_session_packet_without_flag():
    with pytest.raises(ValueError):
        parse_session_packet(struct.pack(">III", 0, 1280, 720))


def test_scrcpy_pts_flag_layout_masks_keyframe_bit():
    pts = 987654
    flags = (1 << 61) | pts
    is_session, actual_flags, size = parse_packet_header(struct.pack(">QI", flags, 1024))
    assert not is_session
    assert actual_flags == flags
    assert size == 1024



def test_h264_config_packet_is_cached_until_media_packet():
    config = b"\x00\x00\x00\x01\x67\x64\x00\x1f"
    media = b"\x00\x00\x00\x01\x65\x88"
    cached, output = merge_h264_config_packet(None, config, True)
    assert cached == config
    assert output is None
    cached, output = merge_h264_config_packet(cached, media, False)
    assert cached is None
    assert output == config + media


def test_h264_media_packet_without_config_passes_through():
    media = b"\x00\x00\x00\x01\x41\x9a"
    cached, output = merge_h264_config_packet(None, media, False)
    assert cached is None
    assert output == media


def test_new_h264_config_replaces_previous_config():
    first = b"old-sps-pps"
    second = b"new-sps-pps"
    cached, output = merge_h264_config_packet(None, first, True)
    assert output is None
    cached, output = merge_h264_config_packet(cached, second, True)
    assert cached == second
    assert output is None
