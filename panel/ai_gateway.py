"""
ai_gateway.py — 内置本地 AI 语音网关（兼容小智 WebSocket v2 协议，完全免激活）

核心特性：
1. 纯 Python 标准库实现 RFC 6455 WebSocket 服务器 + Xiaozhi BinaryProtocol2（零依赖即可启动）
2. 完整语音对话闭环：VAD 语音活动检测 -> ASR（云端 Whisper/SenseVoice 或本地 faster-whisper）
   -> 多大模型（DeepSeek / 豆包 / 千问 / GLM / Kimi / SiliconFlow / OpenAI / Gemini / Ollama / 自定义）
   -> Function Calling 工具调用（抖音放歌/放电影 + NAS 学习类/电影类视频 + 设备原生 MCP 工具桥接）
   -> TTS（默认免费 Edge-TTS 或 OpenAI 兼容 TTS）-> 24kHz Opus 音频流回传机器人
3. 同时提供网页端文字对话测试接口（test_chat），无需唤醒机器人即可测试大模型、抖音与 NAS 控制
"""

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ai_config import get_ai_config_manager, detect_lan_ip, LLM_PROVIDERS
from media_service import get_media_service
from nas_media import get_nas_library, normalize_category, CATEGORY_LABELS
from ogg_opus import (
    pack_opus_frames_to_ogg,
    transcode_audio_to_opus_packets,
    compute_opus_frame_rms_optional,
    detect_audio_backends,
)

logger = logging.getLogger("panel.ai_gateway")

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_OP_CONT = 0x0
WS_OP_TEXT = 0x1
WS_OP_BINARY = 0x2
WS_OP_CLOSE = 0x8
WS_OP_PING = 0x9
WS_OP_PONG = 0xA

_LOCAL_WHISPER_LOCK = threading.Lock()
_LOCAL_WHISPER_CACHE = {}


def _clean_text_for_tts(text: str) -> str:
    """清理 Markdown 符号，使回复更适合语音播报"""
    if not text:
        return ""
    s = re.sub(r"```[\s\S]*?```", "", text)
    s = re.sub(r"[#*_`~>|]", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_think_tags(text: str) -> str:
    """移除 DeepSeek-R1 / Qwen 思考模型可能返回的 <think>...</think> 块"""
    if not text:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


# ==================== 纯 Python RFC 6455 WebSocket 连接封装 ====================

class _WSConnection:
    def __init__(self, sock: socket.socket, addr):
        self.sock = sock
        self.addr = addr
        self.closed = False
        self.headers = {}
        self.path = "/"
        self._send_lock = threading.Lock()
        self._recv_buf = bytearray()

    def _recv_exact(self, n: int) -> bytes:
        while len(self._recv_buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._recv_buf)))
            if not chunk:
                raise EOFError("socket closed")
            self._recv_buf.extend(chunk)
        out = bytes(self._recv_buf[:n])
        del self._recv_buf[:n]
        return out

    def handshake(self) -> bool:
        self.sock.settimeout(10.0)
        while b"\r\n\r\n" not in self._recv_buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                return False
            self._recv_buf.extend(chunk)
            if len(self._recv_buf) > 16384:
                return False

        sep = self._recv_buf.find(b"\r\n\r\n")
        raw_hdr = bytes(self._recv_buf[:sep]).decode("utf-8", errors="replace")
        del self._recv_buf[:sep + 4]

        lines = raw_hdr.split("\r\n")
        if not lines:
            return False
        parts = lines[0].split(" ")
        if len(parts) >= 2:
            self.path = parts[1]

        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                self.headers[k.strip().lower()] = v.strip()

        ws_key = self.headers.get("sec-websocket-key", "")
        if not ws_key:
            self.sock.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
            return False

        accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        ).encode("ascii")
        self.sock.sendall(resp)
        self.sock.settimeout(60.0)
        return True

    def _send_frame(self, opcode: int, payload: bytes):
        if self.closed:
            return False
        length = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(127)
            header.extend(struct.pack(">Q", length))
        with self._send_lock:
            if self.closed:
                return False
            try:
                self.sock.sendall(bytes(header) + payload)
                return True
            except OSError:
                self.closed = True
                return False

    def send_text(self, text: str) -> bool:
        return self._send_frame(WS_OP_TEXT, text.encode("utf-8"))

    def send_json(self, obj: dict) -> bool:
        return self.send_text(json.dumps(obj, ensure_ascii=False))

    def send_binary(self, data: bytes) -> bool:
        return self._send_frame(WS_OP_BINARY, data)

    def send_pong(self, data: bytes = b"") -> bool:
        return self._send_frame(WS_OP_PONG, data)

    def close(self):
        if not self.closed:
            try:
                self._send_frame(WS_OP_CLOSE, b"")
            except Exception:
                pass
            self.closed = True
            try:
                self.sock.close()
            except Exception:
                pass

    def recv_message(self):
        """接收一条完整的 WebSocket 消息（支持分片、自动响应 Ping），返回 (opcode, bytes) 或 (None, None)"""
        frag_opcode = None
        frag_data = bytearray()

        while not self.closed:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._recv_exact(8))[0]

            mask_key = self._recv_exact(4) if masked else b""
            payload = bytearray(self._recv_exact(length)) if length > 0 else bytearray()
            if masked and length > 0:
                for i in range(length):
                    payload[i] ^= mask_key[i & 3]

            if opcode == WS_OP_PING:
                self.send_pong(bytes(payload))
                continue
            if opcode == WS_OP_PONG:
                continue
            if opcode == WS_OP_CLOSE:
                self.closed = True
                return None, None

            if opcode != WS_OP_CONT:
                frag_opcode = opcode
                frag_data = payload
            else:
                frag_data.extend(payload)

            if fin and frag_opcode is not None:
                return frag_opcode, bytes(frag_data)

        return None, None


# ==================== ASR / LLM / TTS 核心服务函数 ====================

def _build_multipart_form(fields: dict, file_field: str, filename: str, file_bytes: bytes, content_type: str):
    boundary = "----XiaozhiBoundary" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        if v is None or v == "":
            continue
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    return body, f"multipart/form-data; boundary={boundary}"


def transcribe_opus_frames(frames, cfg: dict) -> str:
    """将机器人录制的 16kHz 60ms Opus 帧列表转写为文字"""
    if not frames:
        return ""
    ogg_bytes = pack_opus_frames_to_ogg(frames, sample_rate=16000, channels=1, frame_duration_ms=60)
    asr_cfg = cfg.get("asr", {})
    llm_cfg = cfg.get("llm", {})
    mode = asr_cfg.get("mode", "cloud")

    if mode == "local":
        return _transcribe_local_whisper(ogg_bytes, asr_cfg)

    # 云端 ASR（OpenAI Whisper / 硅基流动 SenseVoice / Groq 等兼容接口）
    base_url = (asr_cfg.get("base_url") or "").strip().rstrip("/")
    api_key = (asr_cfg.get("api_key") or "").strip()
    if not api_key and llm_cfg.get("api_key"):
        # 同厂商自动复用 LLM API Key（如都用硅基流动或都用 OpenAI）
        if asr_cfg.get("cloud_preset") == llm_cfg.get("provider") or base_url == (llm_cfg.get("base_url") or "").strip().rstrip("/"):
            api_key = llm_cfg.get("api_key", "").strip()

    if not base_url:
        raise RuntimeError("云端 ASR Base URL 未配置")
    if not api_key:
        raise RuntimeError("云端 ASR API Key 未填写（可在面板「本地 AI 语音网关」配置，或切换为本地离线 ASR）")

    url = base_url + "/audio/transcriptions"
    model = (asr_cfg.get("model") or "whisper-1").strip()
    language = (asr_cfg.get("language") or "zh").strip()

    fields = {"model": model}
    if language and "sensevoice" not in model.lower():
        fields["language"] = language

    body, ctype = _build_multipart_form(fields, "file", "speech.ogg", ogg_bytes, "audio/ogg")
    req = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": ctype,
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return (data.get("text") or "").strip()
    except HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(f"云端 ASR 请求失败 (HTTP {e.code}): {err_body}")
    except URLError as e:
        raise RuntimeError(f"云端 ASR 网络错误: {e.reason}")


def _transcribe_local_whisper(ogg_bytes: bytes, asr_cfg: dict) -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("未安装 faster-whisper，请运行 pip install faster-whisper，或在面板切换为云端 ASR")

    model_size = (asr_cfg.get("local_model") or "base").strip()
    language = (asr_cfg.get("language") or "zh").strip() or None

    with _LOCAL_WHISPER_LOCK:
        model = _LOCAL_WHISPER_CACHE.get(model_size)
        if model is None:
            logger.info("首次加载本地 faster-whisper 模型: %s ...", model_size)
            model = WhisperModel(model_size, device="auto", compute_type="int8")
            _LOCAL_WHISPER_CACHE[model_size] = model

    fd, tmp_path = tempfile.mkstemp(prefix="xz_asr_", suffix=".ogg")
    os.close(fd)
    try:
        with open(tmp_path, "wb") as f:
            f.write(ogg_bytes)
        segments, _ = model.transcribe(tmp_path, language=language, vad_filter=True)
        text = "".join(seg.text for seg in segments).strip()
        return text
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def synthesize_tts_opus(text: str, cfg: dict):
    """将文本合成为 24kHz 单声道 60ms 裸 Opus 包列表"""
    clean = _clean_text_for_tts(text)
    if not clean:
        return []

    tts_cfg = cfg.get("tts", {})
    mode = tts_cfg.get("mode", "edge")

    if mode == "openai":
        mp3_bytes = _tts_openai_compat(clean, tts_cfg, cfg.get("llm", {}))
    else:
        mp3_bytes = _tts_edge(clean, tts_cfg)

    return transcode_audio_to_opus_packets(mp3_bytes, sample_rate=24000, frame_duration_ms=60)


def _tts_edge(text: str, tts_cfg: dict) -> bytes:
    voice = (tts_cfg.get("edge_voice") or "zh-CN-XiaoxiaoNeural").strip()
    rate = (tts_cfg.get("edge_rate") or "+0%").strip()

    try:
        import edge_tts

        async def _run():
            comm = edge_tts.Communicate(text, voice=voice, rate=rate)
            chunks = bytearray()
            async for item in comm.stream():
                if item["type"] == "audio":
                    chunks.extend(item["data"])
            return bytes(chunks)

        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_run())
        finally:
            loop.close()
    except ImportError:
        pass

    # 回退 edge-tts CLI
    import shutil
    cli = shutil.which("edge-tts")
    if not cli:
        raise RuntimeError("未安装 edge-tts，请运行 pip install edge-tts（或切换为 OpenAI 兼容 TTS）")
    fd, tmp_mp3 = tempfile.mkstemp(prefix="xz_tts_", suffix=".mp3")
    os.close(fd)
    try:
        cmd = [cli, "--voice", voice, f"--rate={rate}", "--text", text, "--write-media", tmp_mp3]
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"edge-tts 执行失败: {proc.stderr.decode('utf-8', errors='replace')[:160]}")
        with open(tmp_mp3, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(tmp_mp3)
        except Exception:
            pass


def _tts_openai_compat(text: str, tts_cfg: dict, llm_cfg: dict) -> bytes:
    base_url = (tts_cfg.get("base_url") or "").strip().rstrip("/")
    api_key = (tts_cfg.get("api_key") or llm_cfg.get("api_key") or "").strip()
    if not base_url:
        raise RuntimeError("OpenAI 兼容 TTS Base URL 未配置")
    payload = json.dumps({
        "model": tts_cfg.get("model") or "tts-1",
        "input": text,
        "voice": tts_cfg.get("voice") or "alloy",
        "response_format": "mp3",
    }, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(base_url + "/audio/speech", data=payload, method="POST", headers=headers)
    with urlopen(req, timeout=30) as resp:
        return resp.read()


# ==================== 内置媒体与 NAS 工具定义（OpenAI Tools Schema） ====================

BUILTIN_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "play_douyin_music",
            "description": "当用户要求放歌、听歌、播放某首音乐或某位歌手的歌时调用，直接从抖音网页版搜索并播放。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "歌名、歌手名或音乐关键词，例如「周杰伦 晴天」"},
                    "target": {
                        "type": "string",
                        "enum": ["", "browser", "robot"],
                        "description": "可选播放位置：留空按面板默认设置；用户明确说在电脑播放填 browser，明确说在机器人/喇叭播填 robot",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_douyin_movie",
            "description": "当用户要求放电影、看电影、搜抖音视频时调用，直接在电脑浏览器打开抖音网页版搜索并播放。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "电影名、剧名或视频关键词，例如「流浪地球」"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_nas_video",
            "description": "当用户要求播放 NAS 里的视频、电影或学习课程时调用。支持按分类（学习类 study / 电影类 movie）和关键词精准查找并播放。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "视频名称或关键词，可为空表示播放该分类下的第一个视频"},
                    "category": {
                        "type": "string",
                        "enum": ["", "study", "movie"],
                        "description": "分类：学习类填 study，电影类填 movie，不限定留空",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_nas_videos",
            "description": "查询 NAS 视频库里有哪些视频（可按学习类 study 或电影类 movie 筛选）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["", "study", "movie"],
                        "description": "学习类填 study，电影类填 movie，全部留空",
                    },
                    "keyword": {"type": "string", "description": "可选搜索关键词"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "media_control",
            "description": "控制当前正在播放的音乐或视频：暂停(pause)、继续(resume)、停止(stop)、下一个/下一首(next)、上一个/上一首(prev)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["pause", "resume", "stop", "next", "prev"],
                        "description": "控制动作",
                    },
                },
                "required": ["action"],
            },
        },
    },
]


def _try_direct_media_intent(user_text: str):
    """兜底意图识别：在模型不支持 tools 或未配置 API Key 时，直接响应明确的媒体播放语音指令"""
    t = (user_text or "").strip()
    if not t:
        return None

    # 媒体控制指令
    if re.search(r"^(暂停|暂停播放|停一下)$", t):
        return ("media_control", {"action": "pause"})
    if re.search(r"^(继续|继续播放|恢复播放)$", t):
        return ("media_control", {"action": "resume"})
    if re.search(r"^(停止播放|关闭视频|关闭音乐|别放了|停止)$", t):
        return ("media_control", {"action": "stop"})
    if re.search(r"^(下一首|下一个|下一集|换一首|换一个)$", t):
        return ("media_control", {"action": "next"})
    if re.search(r"^(上一首|上一个|上一集)$", t):
        return ("media_control", {"action": "prev"})

    # NAS 查询
    m_nas_list = re.search(r"(?:nas|家里|本地).*(?:有什么|有哪些|列表|清单).*(学习|电影|视频)?", t, re.IGNORECASE)
    if m_nas_list:
        cat = normalize_category(m_nas_list.group(1) or "")
        return ("list_nas_videos", {"category": cat, "keyword": ""})

    # NAS 播放
    m_nas = re.search(r"(?:播放|放一下|放个|看|打开).*(?:nas|本地|家里)(?:里的|上的|中)?(?:(学习类?|电影类?))?(?:视频|电影|课程)?[：:\s]*(.*)", t, re.IGNORECASE)
    if m_nas:
        cat = normalize_category(m_nas.group(1) or "")
        kw = (m_nas.group(2) or "").strip(" 吧呢啊哦。！？")
        return ("play_nas_video", {"query": kw, "category": cat})

    # 明确学习类视频
    m_study = re.search(r"(?:播放|放一下|放个|看)(?:一个)?学习类(?:视频|课程)?[：:\s]*(.*)", t)
    if m_study:
        kw = (m_study.group(1) or "").strip(" 吧呢啊哦。！？")
        return ("play_nas_video", {"query": kw, "category": "study"})

    # 抖音放电影
    m_movie = re.search(r"(?:放|播放|看|搜一下|打开)(?:一部|一个|个)?(?:抖音(?:网页版)?(?:上的)?)?电影[：:\s]*(.+)", t)
    if m_movie:
        kw = m_movie.group(1).strip(" 吧呢啊哦。！？")
        if kw:
            return ("play_douyin_movie", {"query": kw})

    # 抖音放歌
    m_song = re.search(r"(?:放一?首歌?|播放(?:音乐|歌曲)|听一?首歌?|唱一?首)[：:\s]*(.+)", t)
    if m_song:
        kw = m_song.group(1).strip(" 吧呢啊哦。！？")
        if kw:
            target = "robot" if ("机器人" in t or "喇叭" in t) else ("browser" if "电脑" in t else "")
            return ("play_douyin_music", {"query": kw, "target": target})

    return None


def _execute_tool(name: str, args: dict, session=None, extra_outputs: dict = None) -> str:
    """执行内置媒体/NAS 工具或转发给机器人原生 MCP 工具"""
    ms = get_media_service()
    lib = get_nas_library()
    args = args if isinstance(args, dict) else {}

    if name == "play_douyin_music":
        query = str(args.get("query") or "").strip()
        target = str(args.get("target") or "").strip() or None
        res = ms.play_douyin(query, media_type="music", target=target)
        if res.get("opus_packets") and extra_outputs is not None:
            extra_outputs["robot_audio_packets"] = res["opus_packets"]
            extra_outputs["robot_audio_title"] = res.get("title", query)
        return res.get("message") or res.get("error") or "已处理抖音放歌请求"

    if name == "play_douyin_movie":
        query = str(args.get("query") or "").strip()
        res = ms.play_douyin(query, media_type="movie", target="browser")
        return res.get("message") or res.get("error") or "已处理抖音放电影请求"

    if name == "play_nas_video":
        query = str(args.get("query") or "").strip()
        category = str(args.get("category") or "").strip()
        res = ms.play_nas(query=query, category=category)
        return res.get("message") or res.get("error") or "已处理 NAS 视频播放请求"

    if name == "list_nas_videos":
        category = str(args.get("category") or "").strip()
        keyword = str(args.get("keyword") or "").strip()
        videos = lib.list_videos(category=category, query=keyword, limit=15)
        if not videos:
            summary = lib.get_summary()
            if summary["total"] == 0:
                return "NAS 视频库目前为空，请先在控制面板「NAS 视频库」添加文件夹并扫描。"
            return "未在 NAS 视频库中找到符合条件的视频。"
        cat_label = CATEGORY_LABELS.get(normalize_category(category), "全部")
        names = "、".join(f"《{v['title']}》({v['category_label']})" for v in videos[:10])
        return f"NAS {cat_label}共有 {len(videos)} 个匹配视频，包括：{names}。"

    if name == "media_control":
        action = str(args.get("action") or "").strip()
        res = ms.control_media(action)
        return res.get("message") or res.get("error") or "已执行媒体控制"

    # 桥接转发到设备原生 MCP 工具（如 self.audio_speaker.volume_up / self.get_device_status）
    if session is not None and name.startswith("self."):
        return session.call_device_mcp_tool(name, args)

    return f"未知工具: {name}"


def _call_llm_api(messages, tools, llm_cfg: dict):
    base_url = (llm_cfg.get("base_url") or "").strip().rstrip("/")
    api_key = (llm_cfg.get("api_key") or "").strip()
    model = (llm_cfg.get("model") or "").strip()
    provider = llm_cfg.get("provider") or "custom"
    temperature = float(llm_cfg.get("temperature", 0.7))

    if not base_url:
        raise RuntimeError("大模型 Base URL 未配置")
    if not model:
        raise RuntimeError("大模型名称未配置")
    needs_key = LLM_PROVIDERS.get(provider, {}).get("needs_key", True)
    if needs_key and not api_key:
        raise RuntimeError(f"请先在控制面板填写 {LLM_PROVIDERS.get(provider, {}).get('name', provider)} 的 API Key")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = base_url + "/chat/completions"
    req = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST", headers=headers)
    try:
        with urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        # 若模型不支持 tools 参数（常见于部分本地 Ollama 模型），降级为纯文本对话重试
        if tools and e.code in (400, 404, 422):
            logger.warning("模型返回 HTTP %d，尝试不带 tools 参数重试: %s", e.code, err_body[:120])
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            req2 = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST", headers=headers)
            with urlopen(req2, timeout=45) as resp2:
                return json.loads(resp2.read().decode("utf-8", errors="replace"))
        raise RuntimeError(f"大模型请求失败 (HTTP {e.code}): {err_body}")
    except URLError as e:
        raise RuntimeError(f"大模型网络错误: {e.reason}")


def run_llm_turn(user_text: str, history: list, cfg: dict, session=None):
    """执行一轮完整的 LLM 推理与工具调用

    Returns:
        dict: {"reply": str, "tool_events": list[dict], "robot_audio_packets": list|None, "robot_audio_title": str}
    """
    llm_cfg = cfg.get("llm", {})
    system_prompt = (llm_cfg.get("system_prompt") or "").strip()

    # 若无 API Key（且不是免 Key 的 Ollama），尝试直接走兜底媒体意图，避免纯播放指令也报错
    provider = llm_cfg.get("provider") or "custom"
    needs_key = LLM_PROVIDERS.get(provider, {}).get("needs_key", True)
    extra_outputs = {}
    tool_events = []

    if needs_key and not (llm_cfg.get("api_key") or "").strip():
        direct = _try_direct_media_intent(user_text)
        if direct:
            tname, targs = direct
            tres = _execute_tool(tname, targs, session=session, extra_outputs=extra_outputs)
            tool_events.append({"tool": tname, "args": targs, "result": tres})
            return {
                "reply": tres,
                "tool_events": tool_events,
                "robot_audio_packets": extra_outputs.get("robot_audio_packets"),
                "robot_audio_title": extra_outputs.get("robot_audio_title", ""),
            }
        raise RuntimeError(f"请先在控制面板「大模型设置」中选择模型并填写 API Key")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    max_turns = int(cfg.get("gateway", {}).get("history_turns", 8))
    if history:
        messages.extend(history[-(max_turns * 2):])
    messages.append({"role": "user", "content": user_text})

    # 合并内置工具 + 设备端 MCP 工具
    tools = list(BUILTIN_TOOLS)
    if session is not None:
        for dt in session.device_mcp_tools:
            tools.append({
                "type": "function",
                "function": {
                    "name": dt["name"],
                    "description": dt.get("description", ""),
                    "parameters": dt.get("inputSchema") or {"type": "object", "properties": {}},
                },
            })

    reply_text = ""
    for _round in range(3):
        resp = _call_llm_api(messages, tools, llm_cfg)
        choices = resp.get("choices") or []
        if not choices:
            break
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content = _strip_think_tags(msg.get("content") or "")

        if not tool_calls:
            reply_text = content
            break

        messages.append(msg)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            tname = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            try:
                targs = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except Exception:
                targs = {}
            tres = _execute_tool(tname, targs, session=session, extra_outputs=extra_outputs)
            tool_events.append({"tool": tname, "args": targs, "result": tres})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                "content": tres,
            })

    # 若模型不支持 tools 导致未调用工具，再尝试一次兜底意图识别
    if not tool_events:
        direct = _try_direct_media_intent(user_text)
        if direct:
            tname, targs = direct
            tres = _execute_tool(tname, targs, session=session, extra_outputs=extra_outputs)
            tool_events.append({"tool": tname, "args": targs, "result": tres})
            reply_text = tres

    if not reply_text and tool_events:
        reply_text = tool_events[-1]["result"]
    if not reply_text:
        reply_text = "我听到了，但暂时没有组织好回复。"

    return {
        "reply": reply_text,
        "tool_events": tool_events,
        "robot_audio_packets": extra_outputs.get("robot_audio_packets"),
        "robot_audio_title": extra_outputs.get("robot_audio_title", ""),
    }


# ==================== 机器人 WebSocket 会话处理器 ====================

class _DeviceSession:
    def __init__(self, ws: _WSConnection, gateway):
        self.ws = ws
        self.gateway = gateway
        self.session_id = uuid.uuid4().hex[:12]
        self.device_id = ws.headers.get("device-id", "unknown")
        self.client_id = ws.headers.get("client-id", "")
        self.connected_at = int(time.time())

        self.listening = False
        self.audio_frames = []
        self.speech_started = False
        self.speech_ms = 0
        self.silence_ms = 0
        self.listen_start_ts = 0.0
        self.vad_decoder_state = {}
        self.processing = False
        self.history = []

        self.abort_event = threading.Event()
        self._audio_lock = threading.Lock()
        self._work_thread = None

        # 设备原生 MCP 桥接状态
        self.device_mcp_tools = []
        self._mcp_seq = 1
        self._mcp_waiters = {}
        self._mcp_lock = threading.Lock()

    def stop_active_playback(self):
        self.abort_event.set()

    def _next_mcp_id(self):
        with self._mcp_lock:
            self._mcp_seq += 1
            return self._mcp_seq

    def _init_device_mcp(self):
        init_id = self._next_mcp_id()
        self.ws.send_json({
            "type": "mcp",
            "payload": {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "xiaozhi-local-gateway", "version": "1.0"},
                },
            },
        })
        list_id = self._next_mcp_id()
        self.ws.send_json({
            "type": "mcp",
            "payload": {"jsonrpc": "2.0", "id": list_id, "method": "tools/list", "params": {}},
        })

    def call_device_mcp_tool(self, name: str, args: dict) -> str:
        req_id = self._next_mcp_id()
        evt = threading.Event()
        holder = {}
        with self._mcp_lock:
            self._mcp_waiters[req_id] = (evt, holder)
        self.ws.send_json({
            "type": "mcp",
            "payload": {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": args or {}},
            },
        })
        ok = evt.wait(timeout=5.0)
        with self._mcp_lock:
            self._mcp_waiters.pop(req_id, None)
        if not ok:
            return f"设备执行 {name} 超时"
        return holder.get("text", "已完成")

    def _handle_mcp_message(self, payload: dict):
        req_id = payload.get("id")
        result = payload.get("result")
        error = payload.get("error")

        if isinstance(result, dict) and "tools" in result:
            tools = result.get("tools") or []
            self.device_mcp_tools = [t for t in tools if isinstance(t, dict) and t.get("name")]
            logger.info("已发现设备 MCP 工具 %d 个: %s", len(self.device_mcp_tools), [t["name"] for t in self.device_mcp_tools])
            return

        if req_id is not None:
            with self._mcp_lock:
                waiter = self._mcp_waiters.get(req_id)
            if waiter:
                evt, holder = waiter
                if error:
                    holder["text"] = f"设备错误: {error.get('message', error)}"
                elif isinstance(result, dict):
                    content = result.get("content") or []
                    texts = [c.get("text", "") for c in content if isinstance(c, dict)]
                    holder["text"] = " ".join(t for t in texts if t) or "已完成"
                else:
                    holder["text"] = "已完成"
                evt.set()

    def run(self):
        logger.info("机器人已连接本地网关: device=%s addr=%s session=%s", self.device_id, self.ws.addr, self.session_id)
        try:
            while not self.ws.closed:
                try:
                    opcode, data = self.ws.recv_message()
                except socket.timeout:
                    # 监听中超时兜底触发识别
                    if self.listening and self.audio_frames and not self.processing:
                        self._trigger_process()
                    continue
                except (EOFError, OSError):
                    break

                if opcode is None:
                    break
                if opcode == WS_OP_TEXT:
                    self._on_text(data.decode("utf-8", errors="replace"))
                elif opcode == WS_OP_BINARY:
                    self._on_binary(data)
        finally:
            self.abort_event.set()
            self.ws.close()
            self.gateway.on_session_closed(self)
            logger.info("机器人会话结束: device=%s session=%s", self.device_id, self.session_id)

    def _on_text(self, text: str):
        try:
            msg = json.loads(text)
        except Exception:
            return
        mtype = msg.get("type", "")
        if mtype == "hello":
            self.ws.send_json({
                "type": "hello",
                "transport": "websocket",
                "session_id": self.session_id,
                "audio_params": {
                    "format": "opus",
                    "sample_rate": 24000,
                    "channels": 1,
                    "frame_duration": 60,
                },
            })
            if isinstance(msg.get("features"), dict) and msg["features"].get("mcp"):
                threading.Timer(0.15, self._init_device_mcp).start()
        elif mtype == "listen":
            state = msg.get("state", "")
            if state == "start":
                with self._audio_lock:
                    self.listening = True
                    self.audio_frames = []
                    self.speech_started = False
                    self.speech_ms = 0
                    self.silence_ms = 0
                    self.listen_start_ts = time.time()
            elif state == "stop":
                self._trigger_process()
        elif mtype == "abort":
            logger.info("收到机器人 abort，中止当前播报/放歌")
            self.abort_event.set()
        elif mtype == "mcp":
            payload = msg.get("payload")
            if isinstance(payload, dict):
                self._handle_mcp_message(payload)

    def _on_binary(self, data: bytes):
        if len(data) < 16:
            return
        _ver, mtype, _res, _ts, psize = struct.unpack(">HHIII", data[:16])
        if mtype == 1:
            self._on_text(data[16:16 + psize].decode("utf-8", errors="replace"))
            return
        opus_pkt = data[16:16 + psize]
        if not opus_pkt:
            return

        cfg = get_ai_config_manager().get()
        gw_cfg = cfg.get("gateway", {})
        vad_silence_ms = int(gw_cfg.get("vad_silence_ms", 1200))
        vad_min_speech_ms = int(gw_cfg.get("vad_min_speech_ms", 350))
        max_listen_sec = int(gw_cfg.get("max_listen_sec", 15))

        trigger = False
        with self._audio_lock:
            if not self.listening or self.processing:
                return
            self.audio_frames.append(opus_pkt)
            frame_ms = 60

            rms = compute_opus_frame_rms_optional(opus_pkt, self.vad_decoder_state)
            if rms is not None:
                is_speech = rms > 420.0
            else:
                # 无 PyAV 时使用 Opus VBR 帧长启发式（静音/背景噪通常 <30B，语音 >34B）
                is_speech = len(opus_pkt) >= 34

            if is_speech:
                self.speech_started = True
                self.speech_ms += frame_ms
                self.silence_ms = 0
            elif self.speech_started:
                self.silence_ms += frame_ms

            elapsed = time.time() - self.listen_start_ts
            if self.speech_started and self.speech_ms >= vad_min_speech_ms and self.silence_ms >= vad_silence_ms:
                trigger = True
            elif elapsed >= max_listen_sec and len(self.audio_frames) >= 5:
                trigger = True

        if trigger:
            self._trigger_process()

    def _trigger_process(self):
        with self._audio_lock:
            if self.processing or not self.audio_frames:
                self.listening = False
                return
            frames = list(self.audio_frames)
            self.audio_frames = []
            self.listening = False
            self.processing = True
            self.abort_event.clear()

        t = threading.Thread(target=self._process_utterance, args=(frames,), daemon=True)
        self._work_thread = t
        t.start()

    def _send_opus_stream(self, opus_packets, frame_duration_ms: int = 60):
        ts = int(time.time() * 1000) & 0xFFFFFFFF
        t0 = time.monotonic()
        for idx, pkt in enumerate(opus_packets):
            if self.abort_event.is_set() or self.ws.closed:
                return False
            header = struct.pack(">HHIII", 2, 0, 0, ts, len(pkt))
            if not self.ws.send_binary(header + pkt):
                return False
            ts = (ts + frame_duration_ms) & 0xFFFFFFFF
            # 略快于实时 2ms 预缓冲，防抖动同时不撑爆机器人 56MB 内存缓冲区
            target_t = t0 + (idx + 1) * (frame_duration_ms / 1000.0) - 0.18
            wait = target_t - time.monotonic()
            if wait > 0:
                if self.abort_event.wait(timeout=wait):
                    return False
        return True

    def _process_utterance(self, frames):
        cfg = get_ai_config_manager().get()
        try:
            user_text = transcribe_opus_frames(frames, cfg)
            if not user_text:
                logger.info("ASR 未识别到有效语音，继续监听")
                return

            logger.info("ASR 识别: %s", user_text)
            self.ws.send_json({"type": "stt", "state": "final", "text": user_text})
            self.ws.send_json({"type": "llm", "emotion": "thinking"})

            turn = run_llm_turn(user_text, self.history, cfg, session=self)
            reply = turn["reply"]
            logger.info("LLM 回复: %s (工具=%d)", reply, len(turn["tool_events"]))

            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply})
            max_items = int(cfg.get("gateway", {}).get("history_turns", 8)) * 2
            if len(self.history) > max_items:
                self.history = self.history[-max_items:]

            self.gateway.record_turn(user_text, reply, turn["tool_events"], source="robot")

            # 合成语音并发送给机器人
            tts_packets = synthesize_tts_opus(reply, cfg)
            if self.abort_event.is_set() or self.ws.closed:
                return

            self.ws.send_json({"type": "llm", "emotion": "happy"})
            self.ws.send_json({"type": "tts", "state": "start"})
            self.ws.send_json({"type": "tts", "state": "sentence_start", "text": _clean_text_for_tts(reply)})

            completed = self._send_opus_stream(tts_packets, frame_duration_ms=60)

            # 若有「放歌推送到机器人喇叭」的抖音音频流，紧接着语音回复后播放
            robot_song = turn.get("robot_audio_packets")
            if completed and robot_song and not self.abort_event.is_set():
                song_title = turn.get("robot_audio_title") or "抖音音乐"
                self.ws.send_json({"type": "tts", "state": "sentence_start", "text": f"♪ 正在播放：{song_title}"})
                self._send_opus_stream(robot_song, frame_duration_ms=60)

            if not self.ws.closed:
                self.ws.send_json({"type": "tts", "state": "stop"})
        except Exception as e:
            err_msg = str(e)
            logger.error("语音对话处理异常: %s", err_msg)
            self.gateway.record_turn("(语音)", f"[错误] {err_msg}", [], source="robot")
            # 尽量将简短错误播报回机器人
            try:
                short_err = f"抱歉，处理出错了：{err_msg[:45]}"
                self.ws.send_json({"type": "tts", "state": "start"})
                self.ws.send_json({"type": "tts", "state": "sentence_start", "text": short_err})
                try:
                    err_pkts = synthesize_tts_opus(short_err, cfg)
                    self._send_opus_stream(err_pkts, frame_duration_ms=60)
                except Exception:
                    pass
                self.ws.send_json({"type": "tts", "state": "stop"})
            except Exception:
                pass
        finally:
            with self._audio_lock:
                self.processing = False


# ==================== 本地 AI 网关管理器（单例） ====================

class LocalAIGateway:
    def __init__(self):
        self._lock = threading.RLock()
        self._server_sock = None
        self._thread = None
        self._running = False
        self._host = "0.0.0.0"
        self._port = 8765
        self._sessions = {}
        self._recent_turns = []
        self._web_history = []
        self._last_error = ""
        get_media_service().register_robot_stop_callback(self.stop_all_robot_audio)

    def start(self):
        with self._lock:
            if self._running:
                return True
            cfg = get_ai_config_manager().get()
            gw = cfg.get("gateway", {})
            if not gw.get("enabled", True):
                return False
            self._host = gw.get("host", "0.0.0.0")
            self._port = int(gw.get("port", 8765))
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self._host, self._port))
                sock.listen(16)
                sock.settimeout(1.0)
                self._server_sock = sock
                self._running = True
                self._last_error = ""
                self._thread = threading.Thread(target=self._accept_loop, name="ai_gateway_ws", daemon=True)
                self._thread.start()
                logger.info("本地 AI 语音网关已启动: ws://%s:%d/xiaozhi/v1/", detect_lan_ip(), self._port)
                return True
            except Exception as e:
                self._last_error = str(e)
                logger.error("启动本地 AI 语音网关失败 (端口 %d): %s", self._port, e)
                return False

    def stop(self):
        with self._lock:
            self._running = False
            if self._server_sock:
                try:
                    self._server_sock.close()
                except Exception:
                    pass
                self._server_sock = None
            for sess in list(self._sessions.values()):
                sess.ws.close()
            self._sessions.clear()

    def restart(self):
        self.stop()
        time.sleep(0.2)
        return self.start()

    def stop_all_robot_audio(self):
        with self._lock:
            for sess in list(self._sessions.values()):
                sess.stop_active_playback()

    def _accept_loop(self):
        while self._running and self._server_sock:
            try:
                client_sock, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_client, args=(client_sock, addr), daemon=True)
            t.start()

    def _handle_client(self, client_sock: socket.socket, addr):
        ws = _WSConnection(client_sock, addr)
        try:
            if not ws.handshake():
                ws.close()
                return
            sess = _DeviceSession(ws, self)
            with self._lock:
                self._sessions[sess.session_id] = sess
            sess.run()
        except Exception as e:
            logger.debug("WS 客户端异常 (%s): %s", addr, e)
            ws.close()

    def on_session_closed(self, sess):
        with self._lock:
            self._sessions.pop(sess.session_id, None)

    def record_turn(self, user_text: str, reply: str, tool_events: list, source: str = "robot"):
        with self._lock:
            self._recent_turns.append({
                "ts": int(time.time()),
                "source": source,
                "user": user_text,
                "reply": reply,
                "tools": tool_events or [],
            })
            if len(self._recent_turns) > 30:
                self._recent_turns = self._recent_turns[-30:]

    def test_chat(self, text: str):
        """供控制面板网页端直接文字测试大模型、抖音放歌/放电影和 NAS 视频播放"""
        cfg = get_ai_config_manager().get()
        turn = run_llm_turn(text, self._web_history, cfg, session=None)
        reply = turn["reply"]
        self._web_history.append({"role": "user", "content": text})
        self._web_history.append({"role": "assistant", "content": reply})
        if len(self._web_history) > 16:
            self._web_history = self._web_history[-16:]
        self.record_turn(text, reply, turn["tool_events"], source="panel")
        return {
            "ok": True,
            "reply": reply,
            "tools": turn["tool_events"],
            "media": get_media_service().get_state(),
        }

    def get_status(self, peer_host=None):
        with self._lock:
            lan_ip = detect_lan_ip(peer_host=peer_host)
            cfg = get_ai_config_manager().get()
            llm = cfg.get("llm", {})
            asr = cfg.get("asr", {})
            tts = cfg.get("tts", {})
            return {
                "running": self._running,
                "host": self._host,
                "port": self._port,
                "lan_ip": lan_ip,
                "ws_url": f"ws://{lan_ip}:{self._port}/xiaozhi/v1/",
                "last_error": self._last_error,
                "connected_devices": [
                    {
                        "session_id": s.session_id,
                        "device_id": s.device_id,
                        "addr": s.ws.addr[0],
                        "connected_at": s.connected_at,
                        "mcp_tools": len(s.device_mcp_tools),
                    }
                    for s in self._sessions.values()
                ],
                "active_llm": {
                    "provider": llm.get("provider"),
                    "model": llm.get("model"),
                    "has_key": bool((llm.get("api_key") or "").strip()),
                },
                "active_asr": {
                    "mode": asr.get("mode"),
                    "model": asr.get("local_model") if asr.get("mode") == "local" else asr.get("model"),
                },
                "active_tts": {
                    "mode": tts.get("mode"),
                    "voice": tts.get("edge_voice") if tts.get("mode") == "edge" else tts.get("voice"),
                },
                "backends": detect_audio_backends(),
                "recent_turns": list(self._recent_turns[-12:]),
            }


_gateway = None


def get_ai_gateway() -> LocalAIGateway:
    global _gateway
    if _gateway is None:
        _gateway = LocalAIGateway()
    return _gateway
