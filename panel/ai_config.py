"""
ai_config.py — 本地 AI 语音网关、大模型选择、抖音播放与 NAS 视频库配置管理

配置持久化到 panel/ai_gateway_config.json（已加入 .gitignore，避免泄露 API Key）。
全部仅依赖 Python 标准库。
"""

import copy
import json
import os
import socket
import threading

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_gateway_config.json")

LLM_PROVIDERS = {
    "deepseek": {
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "default_model": "deepseek-chat",
        "needs_key": True,
        "hint": "前往 platform.deepseek.com 获取 API Key",
    },
    "doubao": {
        "name": "豆包 / 火山方舟",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "models": ["doubao-1-5-pro-32k-250115", "doubao-1-5-lite-32k-250115", "doubao-seed-1-6-250615"],
        "default_model": "doubao-1-5-pro-32k-250115",
        "needs_key": True,
        "hint": "填写火山方舟 API Key，模型名可填官方模型 ID 或自定义接入点 ep-xxxx",
    },
    "qwen": {
        "name": "通义千问 (Qwen)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen-plus", "qwen-turbo", "qwen-max", "qwen2.5-72b-instruct"],
        "default_model": "qwen-plus",
        "needs_key": True,
        "hint": "前往百炼控制台 dashscope.console.aliyun.com 获取 API Key",
    },
    "zhipu": {
        "name": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "models": ["glm-4-flash", "glm-4-air", "glm-4-plus"],
        "default_model": "glm-4-flash",
        "needs_key": True,
        "hint": "glm-4-flash 有免费额度，前往 open.bigmodel.cn 获取 API Key",
    },
    "moonshot": {
        "name": "Kimi (Moonshot)",
        "base_url": "https://api.moonshot.cn/v1",
        "models": ["moonshot-v1-8k", "moonshot-v1-32k"],
        "default_model": "moonshot-v1-8k",
        "needs_key": True,
        "hint": "前往 platform.moonshot.cn 获取 API Key",
    },
    "siliconflow": {
        "name": "硅基流动 (SiliconFlow)",
        "base_url": "https://api.siliconflow.cn/v1",
        "models": [
            "Qwen/Qwen2.5-7B-Instruct",
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "THUDM/glm-4-9b-chat",
        ],
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
        "needs_key": True,
        "hint": "免费模型 + 免费 SenseVoice 语音识别一站搞定：cloud.siliconflow.cn",
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "default_model": "gpt-4o-mini",
        "needs_key": True,
        "hint": "支持官方 API 或兼容中转地址",
    },
    "gemini": {
        "name": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "models": ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"],
        "default_model": "gemini-2.5-flash",
        "needs_key": True,
        "hint": "使用 Google AI Studio API Key（OpenAI 兼容接口）",
    },
    "ollama": {
        "name": "本地 Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "models": ["qwen2.5:7b", "deepseek-r1:7b", "llama3.2:3b", "gemma2:9b"],
        "default_model": "qwen2.5:7b",
        "needs_key": False,
        "hint": "本机运行 Ollama 即可离线使用，无需 API Key",
    },
    "custom": {
        "name": "自定义 (OpenAI 兼容)",
        "base_url": "https://api.openai.com/v1",
        "models": [],
        "default_model": "gpt-4o-mini",
        "needs_key": True,
        "hint": "任意兼容 /v1/chat/completions 的大模型服务",
    },
}

ASR_CLOUD_PRESETS = {
    "siliconflow": {
        "name": "硅基流动 SenseVoice（推荐/免费）",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "FunAudioLLM/SenseVoiceSmall",
    },
    "openai": {
        "name": "OpenAI Whisper",
        "base_url": "https://api.openai.com/v1",
        "model": "whisper-1",
    },
    "groq": {
        "name": "Groq Whisper（极速）",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "whisper-large-v3-turbo",
    },
    "custom": {
        "name": "自定义兼容 Whisper 接口",
        "base_url": "",
        "model": "whisper-1",
    },
}

EDGE_TTS_VOICES = [
    {"id": "zh-CN-XiaoxiaoNeural", "name": "晓晓（女声·温柔自然·推荐）"},
    {"id": "zh-CN-XiaoyiNeural", "name": "晓伊（女声·活泼亲切）"},
    {"id": "zh-CN-YunxiNeural", "name": "云希（男声·阳光青年）"},
    {"id": "zh-CN-YunyangNeural", "name": "云扬（男声·播音沉稳）"},
    {"id": "zh-CN-YunjianNeural", "name": "云健（男声·热血故事）"},
    {"id": "zh-CN-liaoning-XiaobeiNeural", "name": "晓北（东北方言·幽默）"},
    {"id": "zh-CN-shaanxi-XiaoniNeural", "name": "晓妮（陕西方言）"},
]

DEFAULT_SYSTEM_PROMPT = (
    "你是智伴小智语音助手，友好、简洁、口语化地回答用户的问题。"
    "回复尽量控制在 1~3 句简短自然的话，方便语音播报，不要使用 Markdown 符号或长列表。"
    "当用户要求放歌、听音乐时，调用 play_douyin_music 工具；"
    "当用户要求在抖音看电影或看视频时，调用 play_douyin_movie 工具；"
    "当用户要求播放或查找 NAS 里的视频（包含学习类或电影类）时，调用 play_nas_video 或 list_nas_videos 工具；"
    "当用户要求暂停、继续、停止、切换下一首/下一个视频时，调用 media_control 工具。"
)

DEFAULT_STUDY_KEYWORDS = [
    "学习", "课程", "教程", "教学", "公开课", "网课", "讲座", "纪录片",
    "英语", "语文", "数学", "物理", "化学", "生物", "历史", "地理",
    "编程", "python", "java", "c++", "算法", "科学", "科普", "百科",
    "绘本", "识字", "拼音", "早教", "启蒙", "古诗", "国学", "儿歌",
    "study", "course", "lesson", "tutorial", "edu", "lecture", "english", "math",
]

DEFAULT_MOVIE_KEYWORDS = [
    "电影", "影院", "大片", "剧场版", "动画", "动漫", "喜剧", "科幻",
    "动作", "悬疑", "爱情", "战争", "剧情", "纪录", "4k", "1080p", "2160p",
    "bluray", "bdrip", "web-dl", "remux", "movie", "film", "cinema", "anime",
]


def default_config():
    return {
        "gateway": {
            "enabled": True,
            "host": "0.0.0.0",
            "port": 8765,
            "vad_silence_ms": 1200,
            "vad_min_speech_ms": 350,
            "max_listen_sec": 15,
            "history_turns": 8,
        },
        "llm": {
            "provider": "deepseek",
            "base_url": LLM_PROVIDERS["deepseek"]["base_url"],
            "api_key": "",
            "model": LLM_PROVIDERS["deepseek"]["default_model"],
            "temperature": 0.7,
            "system_prompt": DEFAULT_SYSTEM_PROMPT,
        },
        "asr": {
            "mode": "cloud",
            "cloud_preset": "siliconflow",
            "base_url": ASR_CLOUD_PRESETS["siliconflow"]["base_url"],
            "api_key": "",
            "model": ASR_CLOUD_PRESETS["siliconflow"]["model"],
            "local_model": "base",
            "language": "zh",
        },
        "tts": {
            "mode": "edge",
            "edge_voice": "zh-CN-XiaoxiaoNeural",
            "edge_rate": "+0%",
            "base_url": "https://api.openai.com/v1",
            "api_key": "",
            "model": "tts-1",
            "voice": "alloy",
        },
        "douyin": {
            "music_target": "browser",
            "movie_target": "browser",
            "browser_mode": "system",
            "cookies_from_browser": "",
        },
        "nas": {
            "enabled": True,
            "play_mode": "web",
            "sources": [],
            "study_keywords": list(DEFAULT_STUDY_KEYWORDS),
            "movie_keywords": list(DEFAULT_MOVIE_KEYWORDS),
            "category_overrides": {},
        },
    }


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    if not isinstance(override, dict):
        return out
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class AIConfigManager:
    def __init__(self, path=CONFIG_PATH):
        self.path = path
        self._lock = threading.RLock()
        self._config = default_config()
        self.load()

    def load(self):
        with self._lock:
            base = default_config()
            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    self._config = _deep_merge(base, saved)
                except Exception:
                    self._config = base
            else:
                self._config = base
            return copy.deepcopy(self._config)

    def get(self):
        with self._lock:
            return copy.deepcopy(self._config)

    def update(self, partial):
        with self._lock:
            if not isinstance(partial, dict):
                return copy.deepcopy(self._config)
            # 对前端列表/字典类覆盖字段做直接替换（如 nas.sources / nas.category_overrides）
            merged = _deep_merge(self._config, partial)
            if "nas" in partial and isinstance(partial["nas"], dict):
                if "sources" in partial["nas"]:
                    merged["nas"]["sources"] = copy.deepcopy(partial["nas"]["sources"])
                if "category_overrides" in partial["nas"]:
                    merged["nas"]["category_overrides"] = copy.deepcopy(partial["nas"]["category_overrides"])
                if "study_keywords" in partial["nas"]:
                    merged["nas"]["study_keywords"] = copy.deepcopy(partial["nas"]["study_keywords"])
                if "movie_keywords" in partial["nas"]:
                    merged["nas"]["movie_keywords"] = copy.deepcopy(partial["nas"]["movie_keywords"])
            self._config = merged
            self._save_unlocked()
            return copy.deepcopy(self._config)

    def _save_unlocked(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._config, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)


def detect_lan_ip(peer_host=None):
    """检测本机局域网 IP，便于生成机器人直连的 ws://<本机IP>:8765/xiaozhi/v1/ 地址"""
    targets = []
    if peer_host and peer_host not in ("localhost", "127.0.0.1"):
        targets.append((peer_host, 8080))
    targets.extend([("192.168.1.1", 80), ("10.0.0.1", 80), ("8.8.8.8", 80)])
    for host, port in targets:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(0.5)
                s.connect((host, port))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except Exception:
            continue
    return "127.0.0.1"


_manager = None


def get_ai_config_manager():
    global _manager
    if _manager is None:
        _manager = AIConfigManager()
    return _manager
