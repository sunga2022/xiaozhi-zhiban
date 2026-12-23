"""
ogg_opus.py — 纯 Python Ogg/Opus 封装与解包工具 + 音频转 Opus 帧流水线

核心作用：
1. 将机器人上传的裸 Opus 帧（16kHz 单声道 60ms）封装为标准 RFC 7845 Ogg/Opus 文件（零外部依赖），
   可直接提交给硅基流动 SenseVoice / OpenAI Whisper / Groq / faster-whisper。
2. 将 TTS 或抖音音视频通过 PyAV (av) 或 ffmpeg 转为标准 24kHz 单声道 60ms 裸 Opus 帧流，
   按 Xiaozhi BinaryProtocol2 格式实时推给机器人喇叭播放。
"""

import io
import os
import shutil
import struct
import subprocess
import tempfile

# Ogg CRC32 查找表（多项式 0x04C11DB7，非反转）
_OGG_CRC_TABLE = []
for _i in range(256):
    _r = _i << 24
    for _ in range(8):
        if _r & 0x80000000:
            _r = ((_r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
        else:
            _r = (_r << 1) & 0xFFFFFFFF
    _OGG_CRC_TABLE.append(_r)


def _ogg_crc(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _OGG_CRC_TABLE[((crc >> 24) ^ b) & 0xFF]
    return crc


def _build_ogg_page(packets, granule_pos: int, serial: int, seq: int, header_type: int = 0) -> bytes:
    """构建单个 Ogg 页"""
    lacing = bytearray()
    body = bytearray()
    for pkt in packets:
        remaining = len(pkt)
        while remaining >= 255:
            lacing.append(255)
            remaining -= 255
        lacing.append(remaining)
        body.extend(pkt)
    header = struct.pack(
        "<4sBBqIIIB",
        b"OggS",
        0,              # version
        header_type,
        granule_pos,
        serial,
        seq,
        0,              # crc placeholder
        len(lacing),
    )
    page = bytearray(header)
    page.extend(lacing)
    page.extend(body)
    crc = _ogg_crc(page)
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def pack_opus_frames_to_ogg(
    frames,
    sample_rate: int = 16000,
    channels: int = 1,
    frame_duration_ms: int = 60,
    serial: int = 0x585A4231,
) -> bytes:
    """将一组裸 Opus 数据包封装为标准 Ogg/Opus 字节流（纯 Python，零依赖）"""
    # RFC 7845: granule position 始终以 48kHz 计
    samples_per_frame_48k = int(48000 * frame_duration_ms / 1000)
    pre_skip = 312

    opus_head = struct.pack(
        "<8sBBHIhB",
        b"OpusHead",
        1,              # version
        channels,
        pre_skip,
        sample_rate,
        0,              # output gain
        0,              # channel mapping family 0
    )
    vendor = b"xiaozhi-zhiban"
    opus_tags = b"OpusTags" + struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", 0)

    out = bytearray()
    out.extend(_build_ogg_page([opus_head], 0, serial, 0, header_type=0x02))  # BOS
    out.extend(_build_ogg_page([opus_tags], 0, serial, 1, header_type=0x00))

    seq = 2
    granule = pre_skip
    total = len(frames)
    if total == 0:
        out.extend(_build_ogg_page([], granule, serial, seq, header_type=0x04))
        return bytes(out)

    # 每页打包最多 15 帧（避免单页 lacing 超过 255 段）
    idx = 0
    while idx < total:
        chunk = []
        seg_count = 0
        while idx < total and len(chunk) < 15:
            pkt = frames[idx]
            need_segs = (len(pkt) // 255) + 1
            if chunk and seg_count + need_segs > 250:
                break
            chunk.append(pkt)
            seg_count += need_segs
            granule += samples_per_frame_48k
            idx += 1
        htype = 0x04 if idx >= total else 0x00  # EOS on last page
        out.extend(_build_ogg_page(chunk, granule, serial, seq, header_type=htype))
        seq += 1

    return bytes(out)


def extract_opus_packets_from_ogg(data: bytes):
    """从 Ogg/Opus 字节流中提取所有裸 Opus 音频包（跳过 OpusHead 与 OpusTags）"""
    packets = []
    pos = 0
    n = len(data)
    cur_pkt = bytearray()

    while pos + 27 <= n:
        if data[pos:pos + 4] != b"OggS":
            next_pos = data.find(b"OggS", pos + 1)
            if next_pos < 0:
                break
            pos = next_pos
            continue
        num_segments = data[pos + 26]
        seg_table_start = pos + 27
        seg_table_end = seg_table_start + num_segments
        if seg_table_end > n:
            break
        seg_table = data[seg_table_start:seg_table_end]
        body_pos = seg_table_end
        page_body_len = sum(seg_table)
        if body_pos + page_body_len > n:
            break

        for seg_len in seg_table:
            cur_pkt.extend(data[body_pos:body_pos + seg_len])
            body_pos += seg_len
            if seg_len < 255:
                pkt_bytes = bytes(cur_pkt)
                cur_pkt.clear()
                if pkt_bytes and not pkt_bytes.startswith(b"OpusHead") and not pkt_bytes.startswith(b"OpusTags"):
                    packets.append(pkt_bytes)

        pos = body_pos

    if cur_pkt:
        pkt_bytes = bytes(cur_pkt)
        if not pkt_bytes.startswith(b"OpusHead") and not pkt_bytes.startswith(b"OpusTags"):
            packets.append(pkt_bytes)

    return packets


def detect_audio_backends():
    """检测本机可用的音频编解码后端"""
    has_av = False
    try:
        import av  # noqa: F401
        has_av = True
    except Exception:
        pass

    ffmpeg_path = shutil.which("ffmpeg")
    has_edge_tts = False
    try:
        import edge_tts  # noqa: F401
        has_edge_tts = True
    except Exception:
        if shutil.which("edge-tts"):
            has_edge_tts = True

    has_yt_dlp = False
    try:
        import yt_dlp  # noqa: F401
        has_yt_dlp = True
    except Exception:
        if shutil.which("yt-dlp"):
            has_yt_dlp = True

    has_faster_whisper = False
    try:
        import faster_whisper  # noqa: F401
        has_faster_whisper = True
    except Exception:
        pass

    return {
        "pyav": has_av,
        "ffmpeg": bool(ffmpeg_path),
        "ffmpeg_path": ffmpeg_path or "",
        "edge_tts": has_edge_tts,
        "yt_dlp": has_yt_dlp,
        "faster_whisper": has_faster_whisper,
        "opus_encode_ready": has_av or bool(ffmpeg_path),
    }


def _transcode_via_pyav(src, sample_rate: int = 24000, frame_duration_ms: int = 60):
    """使用 PyAV 将音频文件/字节流编码为裸 Opus 包列表"""
    import av

    in_obj = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
    out_buf = io.BytesIO()
    in_container = av.open(in_obj)
    try:
        audio_stream = next((s for s in in_container.streams if s.type == "audio"), None)
        if audio_stream is None:
            return []
        out_container = av.open(out_buf, mode="w", format="ogg")
        out_stream = out_container.add_stream("libopus", rate=sample_rate)
        out_stream.layout = "mono"
        out_stream.bit_rate = 32000
        try:
            out_stream.options = {"frame_duration": str(frame_duration_ms)}
        except Exception:
            pass

        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=sample_rate,
        )
        for frame in in_container.decode(audio_stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames] if resampled_frames is not None else []
            for rf in resampled_frames:
                for pkt in out_stream.encode(rf):
                    out_container.mux(pkt)
        for pkt in out_stream.encode(None):
            out_container.mux(pkt)
        out_container.close()
    finally:
        in_container.close()

    return extract_opus_packets_from_ogg(out_buf.getvalue())


def _transcode_via_ffmpeg(src, sample_rate: int = 24000, frame_duration_ms: int = 60):
    """使用 ffmpeg CLI 将音频文件/字节流/URL 编码为裸 Opus 包列表"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg 或 PyAV (av)，请运行 pip install av 或安装 ffmpeg")

    tmp_in = None
    try:
        if isinstance(src, (bytes, bytearray)):
            fd, tmp_in = tempfile.mkstemp(prefix="xz_in_", suffix=".audio")
            os.close(fd)
            with open(tmp_in, "wb") as f:
                f.write(src)
            in_arg = tmp_in
        else:
            in_arg = str(src)

        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", in_arg,
            "-vn",
            "-ac", "1",
            "-ar", str(sample_rate),
            "-c:a", "libopus",
            "-b:a", "32k",
            "-frame_duration", str(frame_duration_ms),
            "-vbr", "on",
            "-f", "ogg",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=180)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg 转码失败: {err[:200]}")
        return extract_opus_packets_from_ogg(proc.stdout)
    finally:
        if tmp_in and os.path.exists(tmp_in):
            try:
                os.unlink(tmp_in)
            except Exception:
                pass


def transcode_audio_to_opus_packets(src, sample_rate: int = 24000, frame_duration_ms: int = 60):
    """将音频字节、本地文件路径或 URL 转为 24kHz 单声道 60ms 裸 Opus 包列表"""
    # URL 流优先走 ffmpeg（支持 HTTP headers/重连），字节流/文件优先 PyAV
    is_url = isinstance(src, str) and (src.startswith("http://") or src.startswith("https://"))
    if not is_url:
        try:
            import av  # noqa: F401
            return _transcode_via_pyav(src, sample_rate=sample_rate, frame_duration_ms=frame_duration_ms)
        except ImportError:
            pass
        except Exception:
            if shutil.which("ffmpeg"):
                return _transcode_via_ffmpeg(src, sample_rate=sample_rate, frame_duration_ms=frame_duration_ms)
            raise

    if shutil.which("ffmpeg"):
        return _transcode_via_ffmpeg(src, sample_rate=sample_rate, frame_duration_ms=frame_duration_ms)

    # 无 ffmpeg 时尝试 PyAV 直接打开
    try:
        return _transcode_via_pyav(src, sample_rate=sample_rate, frame_duration_ms=frame_duration_ms)
    except ImportError:
        raise RuntimeError("需要安装 PyAV (pip install av) 或系统安装 ffmpeg 才能输出机器人语音/音频")


def compute_opus_frame_rms_optional(opus_bytes: bytes, decoder_state: dict):
    """若本机有 PyAV，解码单帧 Opus 计算 PCM RMS 能量用于精确 VAD；否则返回 None 走帧长能量启发式"""
    if decoder_state.get("disabled"):
        return None
    try:
        if "codec" not in decoder_state:
            import av
            codec = av.CodecContext.create("libopus", "r")
            codec.sample_rate = 16000
            codec.layout = "mono"
            decoder_state["codec"] = codec
            decoder_state["Packet"] = av.Packet
        pkt = decoder_state["Packet"](opus_bytes)
        frames = decoder_state["codec"].decode(pkt)
        total_sq = 0.0
        total_n = 0
        for fr in frames:
            raw = fr.to_ndarray()
            # raw 可能为 float32 (-1..1) 或 int16
            flat = raw.reshape(-1)
            if len(flat) == 0:
                continue
            if flat.dtype.kind == "f":
                s = float((flat.astype("float64") ** 2).mean()) ** 0.5
                return s * 32768.0
            else:
                s = float((flat.astype("float64") ** 2).mean()) ** 0.5
                return s
        return 0.0 if total_n == 0 else (total_sq / total_n) ** 0.5
    except Exception:
        decoder_state["disabled"] = True
        return None
