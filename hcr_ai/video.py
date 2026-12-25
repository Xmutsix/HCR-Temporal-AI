"""Low-latency persistent scrcpy H.264 video capture.

Uses a dedicated scrcpy server session (unique SCID) so the existing, proven
control-only scrcpy session remains independent. Frames are decoded continuously
with PyAV and exposed through a bounded latest-frame queue.
"""
from __future__ import annotations

import os
import queue
import socket
import struct
import subprocess
import tempfile
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


H264_CODEC_ID = 0x68323634
MAX_PACKET_SIZE = 64 * 1024 * 1024
VIDEO_SCID = "7e57a11c"
VIDEO_PORT = 27184


@dataclass
class CapturedFrame:
    image_bgr: np.ndarray
    pts_us: int
    received_ns: int
    sequence: int


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = sock.recv(size - len(chunks))
        if not part:
            raise ConnectionError("scrcpy video socket closed")
        chunks.extend(part)
    return bytes(chunks)


def parse_session_packet(header: bytes):
    """Return (width, height) from a 4.1+ 12-byte session metadata packet."""
    if len(header) != 12:
        raise ValueError("scrcpy session header must be 12 bytes")
    # Layout: 4-byte flags/reserved, 4-byte width, 4-byte height.
    flags = struct.unpack(">I", header[:4])[0]
    if not (flags & 0x80000000):
        raise ValueError("scrcpy session packet flag is missing")
    width, height = struct.unpack(">II", header[4:12])
    if not width or not height:
        raise ValueError(f"invalid scrcpy session dimensions: {width}x{height}")
    return width, height


def merge_h264_config_packet(config_packet, payload: bytes, is_config: bool):
    """Cache SPS/PPS config packets and prepend them to the next media packet."""
    if is_config:
        return payload, None
    if config_packet is not None:
        return None, config_packet + payload
    return None, payload


def parse_packet_header(header: bytes):
    """Return (is_session, flags_pts, payload_size) for a 12-byte scrcpy header."""
    if len(header) != 12:
        raise ValueError("scrcpy packet header must be 12 bytes")
    if header[0] & 0x80:
        return True, 0, 0
    pts_flags = struct.unpack(">Q", header[:8])[0]
    size = struct.unpack(">I", header[8:])[0]
    if size <= 0 or size > MAX_PACKET_SIZE:
        raise ValueError(f"invalid scrcpy video packet size: {size}")
    return False, pts_flags, size


def frame_to_bgr(frame):
    """Convert decoded PyAV frames to BGR, bypassing swscale for yuv420p."""
    pixel_format = getattr(getattr(frame, "format", None), "name", "")
    if pixel_format != "yuv420p":
        return frame.to_ndarray(format="bgr24")

    width, height = int(frame.width), int(frame.height)
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(
            f"yuv420p requires positive even dimensions, got {width}x{height}")
    if len(frame.planes) != 3:
        raise ValueError(
            f"yuv420p expected 3 planes, got {len(frame.planes)}")

    packed_planes = []
    for plane, plane_width, plane_height in (
        (frame.planes[0], width, height),
        (frame.planes[1], width // 2, height // 2),
        (frame.planes[2], width // 2, height // 2),
    ):
        stride = int(plane.line_size)
        if stride < plane_width:
            raise ValueError(
                f"invalid yuv420p plane stride {stride} < width {plane_width}")
        raw = np.frombuffer(bytes(plane), dtype=np.uint8)
        required = stride * plane_height
        if raw.size < required:
            raise ValueError(
                f"short yuv420p plane buffer: {raw.size} < {required}")
        rows = raw[:required].reshape(plane_height, stride)
        packed_planes.append(rows[:, :plane_width].reshape(-1))

    # OpenCV's I420 layout is Y followed by U then V, with no row padding.
    i420 = np.concatenate(packed_planes).reshape(height * 3 // 2, width)
    import cv2
    return cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)


class ScrcpyVideoStream:
    """Start an isolated video-only scrcpy session and decode frames continuously."""

    def __init__(self, adb, server_jar=None, version=None, host="127.0.0.1",
                 port=VIDEO_PORT, max_size=1280, max_fps=30, bit_rate=8_000_000,
                 queue_size=180, log_path=None, diagnostic_log_path=None):
        self.adb = adb
        self.server_jar = server_jar
        self.version = version
        self.host, self.port = host, int(port)
        self.max_size, self.max_fps = int(max_size), int(max_fps)
        self.bit_rate = int(bit_rate)
        self.log_path = log_path or os.path.join(
            tempfile.gettempdir(), "hcr_scrcpy_video.log")
        self.diagnostic_log_path = diagnostic_log_path or os.path.join(
            tempfile.gettempdir(), "hcr_scrcpy_decoder.log")
        self._recent_packets = deque(maxlen=24)
        self._diagnostic_lock = threading.Lock()
        self.frames = queue.Queue(maxsize=max(2, int(queue_size)))
        self.stop_event = threading.Event()
        self.thread = None
        self.sock = None
        self.log_file = None
        self.process = None
        self.codec_id = None
        self.width = self.height = 0
        self.frames_decoded = 0
        self.frames_dropped = 0
        self.current_fps = 0.0
        self._fps_window_start = time.monotonic()
        self._fps_window_count = 0
        self.last_error = None
        self._decoder = None
        self._config_packet = None

    def _diag(self, message):
        """Append decoder diagnostics without mixing them into scrcpy server output."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with self._diagnostic_lock:
                with open(self.diagnostic_log_path, "a", encoding="utf-8") as log:
                    log.write(f"[{stamp}] {message}\n")
        except OSError:
            pass

    @staticmethod
    def _nal_types(payload: bytes):
        """Return H.264 NAL unit types found in Annex-B or 4-byte length-prefixed data."""
        found = []
        i = 0
        n = len(payload)
        while i + 4 < n and len(found) < 16:
            if payload[i:i + 4] == b"\x00\x00\x00\x01":
                start = i + 4
                if start < n:
                    found.append(payload[start] & 0x1F)
                i = start + 1
            elif payload[i:i + 3] == b"\x00\x00\x01":
                start = i + 3
                if start < n:
                    found.append(payload[start] & 0x1F)
                i = start + 1
            else:
                # scrcpy/FFmpeg normally uses Annex-B; also recognize AVCC lengths.
                length = int.from_bytes(payload[i:i + 4], "big")
                if 0 < length <= n - i - 4:
                    nal = i + 4
                    found.append(payload[nal] & 0x1F)
                    i = nal + length
                else:
                    i += 1
        return found

    @staticmethod
    def _find_server():
        from .control import _find_scrcpy_server, _scrcpy_version
        return _find_scrcpy_server(), _scrcpy_version

    def start(self):
        from .control import _find_scrcpy_server, _scrcpy_version
        jar = self.server_jar or _find_scrcpy_server()
        if not jar or not os.path.isfile(jar):
            raise FileNotFoundError(
                "scrcpy-server not found; install scrcpy or set control.scrcpy_server")
        version = self.version or _scrcpy_version(jar) or "2.4"
        # This SCID and port isolate video from the existing control-only session.
        abstract = f"localabstract:scrcpy_{self._scid_hex()}"
        try:
            self.adb.shell("pkill", "-f", f"scrcpy.Server.*scid={self._scid_hex()}")
        except Exception:
            pass
        time.sleep(0.2)
        subprocess.run(self.adb._base() + ["forward", "--remove", f"tcp:{self.port}"],
                       capture_output=True, timeout=self.adb.timeout)
        self.adb.push(jar, "/data/local/tmp/hcr-scrcpy-video.jar")
        self.adb.forward(f"tcp:{self.port}", abstract)
        self.log_file = open(self.log_path, "w", buffering=1)
        args = [
            "shell", "CLASSPATH=/data/local/tmp/hcr-scrcpy-video.jar",
            "app_process", "/", "com.genymobile.scrcpy.Server", str(version),
            "tunnel_forward=true", "video=true", "audio=false", "control=false",
            "cleanup=false", f"scid={self._scid_hex()}",
            f"max_size={self.max_size}", f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bit_rate}", "send_frame_meta=true",
            "send_device_meta=true",
            # send_stream_meta controls whether codec/session metadata is sent.
            # It must be true: the client expects codec id + the initial 12-byte
            # SESSION packet before the framed H.264 packets.
            ("send_stream_meta=true" if tuple(int(x) for x in version.split(".")[:2]) >= (4, 0)
             else "send_codec_meta=true"),
        ]
        self.process = subprocess.Popen(
            self.adb._base() + args, stdout=self.log_file, stderr=self.log_file)
        # With adb forward, the local TCP listener may accept before the remote
        # Android abstract socket is ready. Therefore a successful TCP connect is
        # not enough: retry the complete scrcpy handshake until metadata arrives.
        deadline = time.monotonic() + 15
        last = None
        last_session_header = None
        while time.monotonic() < deadline:
            candidate = None
            try:
                candidate = socket.create_connection((self.host, self.port), timeout=1.0)
                candidate.settimeout(1.5)
                # First socket in forward mode: dummy byte, 64-byte device name,
                # then stream metadata (codec id + initial width + height).
                dummy = recv_exact(candidate, 1)
                if dummy != b"\x00":
                    raise RuntimeError(
                        f"unexpected scrcpy forward handshake byte: {dummy!r}")
                recv_exact(candidate, 64)
                if tuple(int(x) for x in version.split(".")[:2]) >= (4, 0):
                    # scrcpy 4.x sends only the codec id here. The initial
                    # resolution is a SESSION packet in the framed video stream.
                    codec = struct.unpack(">I", recv_exact(candidate, 4))[0]
                    session_header = recv_exact(candidate, 12)
                    last_session_header = session_header.hex(" ")
                    width, height = parse_session_packet(session_header)
                else:
                    # Older protocol: codec id + width + height in one 12-byte block.
                    codec, width, height = struct.unpack(">III", recv_exact(candidate, 12))
                if codec != H264_CODEC_ID:
                    raise RuntimeError(
                        f"scrcpy video codec 0x{codec:08x} is not H.264")
                if not width or not height:
                    raise RuntimeError("scrcpy returned invalid video dimensions")
                self.sock = candidate
                self.codec_id, self.width, self.height = codec, width, height
                break
            except (OSError, ConnectionError, RuntimeError, ValueError, struct.error) as exc:
                last = exc
                if candidate is not None:
                    try:
                        candidate.close()
                    except OSError:
                        pass
                if self.process is not None and self.process.poll() is not None:
                    break
                time.sleep(0.15)
        if self.sock is None:
            try:
                with open(self.log_path, "r", errors="replace") as log:
                    server_log = "".join(log.readlines()[-40:])
            except OSError:
                server_log = "(server log unavailable)"
            exit_code = self.process.poll() if self.process is not None else "unknown"
            raise ConnectionError(
                f"scrcpy video handshake failed after 15s: {last}\n"
                f"Last SESSION header bytes: {last_session_header or 'not received'}\n"
                f"Server process exit code: {exit_code}\n"
                f"Server log:\n{server_log}")
        self.sock.settimeout(None)
        try:
            import av
        except ImportError as exc:
            raise RuntimeError(
                "PyAV is required for persistent scrcpy video decoding. "
                "Install only this package: python -m pip install av") from exc
        self._decoder = av.CodecContext.create("h264", "r")
        self._recent_packets.clear()
        self._diag(
            f"START PyAV={av.__version__}; FFmpeg={av.library_versions}; "
            f"codec=h264; stream={self.width}x{self.height}; "
            f"SCID={self._scid_hex()}")
        self.sock.settimeout(None)
        self.thread = threading.Thread(target=self._reader, name="scrcpy-video", daemon=True)
        self.thread.start()
        print(f"[video] scrcpy H.264 stream {self.width}x{self.height} "
              f"at up to {self.max_fps} FPS (SCID {self._scid_hex()})")
        return self

    @staticmethod
    def _scid_hex():
        return VIDEO_SCID

    def _reader(self):
        import av
        try:
            while not self.stop_event.is_set():
                header = recv_exact(self.sock, 12)
                is_session, pts_flags, size = parse_packet_header(header)
                if is_session:
                    self.width, self.height = parse_session_packet(header)
                    self._diag(f"SESSION dimensions={self.width}x{self.height} "
                               f"header={header.hex(' ')}")
                    continue
                payload = recv_exact(self.sock, size)
                # scrcpy sends H.264 codec configuration (SPS/PPS) as a
                # separate CONFIG packet. FFmpeg must receive it together
                # with the following media packet; sending CONFIG by itself
                # can make avcodec_send_packet() reject the data.
                is_config = bool(pts_flags & (1 << 62))
                self._config_packet, payload = merge_h264_config_packet(
                    self._config_packet, payload, is_config)
                if payload is None:
                    continue

                pts_us = pts_flags & ((1 << 61) - 1)
                is_keyframe = bool(pts_flags & (1 << 61))
                packet_info = (
                    f"size={size}, config={is_config}, keyframe={is_keyframe}, "
                    f"pts_us={pts_us}, nal_types={self._nal_types(payload)}, "
                    f"prefix={payload[:48].hex(' ')}")
                self._recent_packets.append(packet_info)
                packet = av.Packet(payload)
                packet.pts = None if is_config else pts_us
                packet.dts = packet.pts
                packet.time_base = Fraction(1, 1_000_000)
                try:
                    decoded = self._decoder.decode(packet)
                except Exception:
                    self._diag(
                        "DECODE ERROR\n" + traceback.format_exc() +
                        "\nLast packets (oldest first):\n  " +
                        "\n  ".join(self._recent_packets))
                    raise
                for frame in decoded:
                    frame_format = getattr(getattr(frame, "format", None), "name", "unknown")
                    plane_info = [
                        (p.width, p.height, p.line_size, p.buffer_size)
                        for p in frame.planes
                    ]
                    frame_info = (
                        f"width={frame.width}, height={frame.height}, "
                        f"format={frame_format}, planes={plane_info}")
                    try:
                        image = frame_to_bgr(frame)
                    except Exception:
                        self._diag(
                            "FRAME CONVERSION ERROR: " + frame_info + "\\n" +
                            traceback.format_exc())
                        raise
                    self.frames_decoded += 1
                    self._fps_window_count += 1
                    now = time.monotonic()
                    elapsed = now - self._fps_window_start
                    if elapsed >= 1.0:
                        self.current_fps = self._fps_window_count / elapsed
                        self._fps_window_count = 0
                        self._fps_window_start = now
                    item = CapturedFrame(
                        image_bgr=image, pts_us=int(frame.pts or pts_us),
                        received_ns=time.monotonic_ns(), sequence=self.frames_decoded)
                    try:
                        self.frames.put_nowait(item)
                    except queue.Full:
                        try:
                            self.frames.get_nowait()
                        except queue.Empty:
                            pass
                        self.frames_dropped += 1
                        self.frames.put_nowait(item)
        except Exception as exc:
            if not self.stop_event.is_set():
                self.last_error = exc
                self._diag(
                    f"STREAM STOPPED: {type(exc).__name__}: {exc}\n" +
                    traceback.format_exc())
                print(f"[video] stream stopped: {type(exc).__name__}: {exc}")
                print(f"[video] decoder diagnostics: {self.diagnostic_log_path}")

    def read_latest(self, timeout=2.0):
        """Wait for a frame, then discard stale queued frames to minimize PLAY latency."""
        try:
            item = self.frames.get(timeout=timeout)
        except queue.Empty:
            if self.last_error is not None:
                raise RuntimeError(f"scrcpy video decoder failed: {self.last_error}")
            raise
        while True:
            try:
                item = self.frames.get_nowait()
            except queue.Empty:
                return item

    def read_all(self, timeout=2.0):
        """Wait for one frame, then return the full queued batch for loss-minimized RECORD."""
        try:
            items = [self.frames.get(timeout=timeout)]
        except queue.Empty:
            if self.last_error is not None:
                raise RuntimeError(f"scrcpy video decoder failed: {self.last_error}")
            raise
        items.extend(self.drain())
        return items

    def drain(self):
        """Return all currently queued frames in timestamp order (for RECORD)."""
        items = []
        while True:
            try:
                items.append(self.frames.get_nowait())
            except queue.Empty:
                return items

    def close(self):
        self.stop_event.set()
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
        if self.thread is not None:
            self.thread.join(timeout=3)
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        try:
            subprocess.run(self.adb._base() + [
                "forward", "--remove", f"tcp:{self.port}"],
                capture_output=True, timeout=self.adb.timeout)
        except Exception:
            pass
        if self.log_file is not None:
            self.log_file.close()
