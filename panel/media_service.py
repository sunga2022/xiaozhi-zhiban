"""
media_service.py — 抖音网页版播放（放歌/放电影）与 NAS 视频统一媒体控制器

支持：
1. 抖音网页版放电影/放视频：构造抖音网页版搜索/视频链接，自动在电脑浏览器打开并同步到面板媒体中心
2. 抖音网页版放歌：支持两种模式（面板自由切换）：
   - browser：在电脑浏览器直接打开抖音网页版播放
   - robot：使用 yt-dlp 从抖音网页版解析音频流并转码为 24kHz Opus 推送到机器人喇叭播放（失败自动优雅回退到浏览器）
3. NAS 视频播放（学习类 / 电影类）：支持面板内置 HTML5 视频播放器（支持 Range 拖拽/全屏/连播）或本机系统播放器
4. 媒体控制：暂停 / 继续 / 停止 / 下一个 / 上一个（实时推送给面板网页播放器 & 中断机器人音频流）
"""

import logging
import shutil
import subprocess
import threading
import time
import webbrowser
from urllib.parse import quote

from ai_config import get_ai_config_manager
from nas_media import get_nas_library, normalize_category, CATEGORY_LABELS
from ogg_opus import transcode_audio_to_opus_packets

logger = logging.getLogger("panel.media_service")


def build_douyin_search_url(query: str, media_type: str = "music") -> str:
    """构造抖音网页版搜索直达链接"""
    q = (query or "").strip()
    if media_type == "movie":
        if q and "电影" not in q and "影视" not in q and "完整版" not in q:
            search_text = f"{q} 电影"
        else:
            search_text = q or "热门电影"
    else:
        search_text = q or "热门歌曲"
    return f"https://www.douyin.com/search/{quote(search_text)}?type=video"


def _resolve_douyin_audio_via_ytdlp(query: str, cookies_from_browser: str = ""):
    """尝试通过 yt-dlp 解析抖音视频直链音频流（用于机器人喇叭放歌模式）

    Returns:
        dict: {"ok": True, "audio_url": str, "title": str, "webpage_url": str}
              或 {"ok": False, "error": str}
    """
    q = (query or "").strip()
    target_input = q if (q.startswith("http://") or q.startswith("https://")) else build_douyin_search_url(q, "music")

    # 优先 Python 模块 yt_dlp
    try:
        import yt_dlp
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "format": "bestaudio/best",
            "noplaylist": True,
            "playlistend": 1,
            "socket_timeout": 15,
        }
        if cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(target_input, download=False)
            if isinstance(info, dict) and "entries" in info:
                entries = [e for e in (info.get("entries") or []) if e]
                info = entries[0] if entries else None
            if isinstance(info, dict) and info.get("url"):
                return {
                    "ok": True,
                    "audio_url": info["url"],
                    "title": info.get("title") or q,
                    "webpage_url": info.get("webpage_url") or target_input,
                }
            return {"ok": False, "error": "抖音页面未返回可直连音频流（可能需要配置浏览器 Cookie）"}
    except ImportError:
        pass
    except Exception as e:
        return {"ok": False, "error": f"yt-dlp 解析抖音失败: {str(e)[:160]}"}

    # 回退 yt-dlp CLI
    ytdlp_bin = shutil.which("yt-dlp")
    if not ytdlp_bin:
        return {"ok": False, "error": "未安装 yt-dlp，无法提取抖音音频流到机器人"}

    cmd = [ytdlp_bin, "-f", "bestaudio/best", "--playlist-end", "1", "-g", "--no-warnings"]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    cmd.append(target_input)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("http")]
        if proc.returncode == 0 and lines:
            return {
                "ok": True,
                "audio_url": lines[0],
                "title": q,
                "webpage_url": target_input,
            }
        err = (proc.stderr or "").strip()[:160]
        return {"ok": False, "error": err or "yt-dlp 未解析到音频流"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


class MediaService:
    def __init__(self):
        self._lock = threading.RLock()
        self._event_seq = 0
        self._panel_port = 3000
        self._last_player_heartbeat = 0.0
        self._robot_stop_cb = None
        self._state = {
            "active": False,
            "source": "",          # "douyin" | "nas"
            "media_type": "",      # "music" | "movie" | "video"
            "target": "",          # "browser" | "robot" | "web" | "system"
            "status": "idle",      # "idle" | "playing" | "paused" | "stopped"
            "title": "",
            "query": "",
            "category": "",
            "category_label": "",
            "url": "",
            "video_id": "",
            "playlist": [],
            "playlist_index": 0,
            "updated_at": 0,
            "command": None,       # {"seq": int, "action": "play"|"pause"|"resume"|"stop", ...}
        }

    def set_panel_port(self, port: int):
        self._panel_port = int(port or 3000)

    def register_robot_stop_callback(self, cb):
        self._robot_stop_cb = cb

    def note_player_heartbeat(self):
        with self._lock:
            self._last_player_heartbeat = time.time()

    def is_web_player_connected(self):
        with self._lock:
            return (time.time() - self._last_player_heartbeat) < 8.0

    def get_state(self):
        with self._lock:
            return {
                "seq": self._event_seq,
                "player_connected": (time.time() - self._last_player_heartbeat) < 8.0,
                **self._state,
            }

    def _emit_command(self, action: str, extra: dict = None):
        self._event_seq += 1
        cmd = {"seq": self._event_seq, "action": action, "ts": int(time.time())}
        if extra:
            cmd.update(extra)
        self._state["command"] = cmd
        self._state["updated_at"] = int(time.time())
        return cmd

    def play_douyin(self, query: str, media_type: str = "music", target: str = None):
        """通过抖音网页版播放音乐或电影

        Returns:
            dict: 包含 ok, message, url, target, 以及可选 opus_packets（机器人喇叭模式）
        """
        cfg = get_ai_config_manager().get()
        dy_cfg = cfg.get("douyin", {})
        media_type = "movie" if media_type == "movie" else "music"
        if not target:
            target = dy_cfg.get("movie_target", "browser") if media_type == "movie" else dy_cfg.get("music_target", "browser")
        if media_type == "movie":
            target = "browser"  # 电影/视频始终走电脑浏览器抖音网页版

        douyin_url = (query or "").strip()
        if not (douyin_url.startswith("http://") or douyin_url.startswith("https://")):
            douyin_url = build_douyin_search_url(query, media_type)

        title = (query or "").strip() or ("抖音电影" if media_type == "movie" else "抖音音乐")

        # 模式 1：放歌并推送音频到机器人喇叭
        if target == "robot" and media_type == "music":
            cookies_browser = dy_cfg.get("cookies_from_browser", "")
            resolved = _resolve_douyin_audio_via_ytdlp(query, cookies_from_browser=cookies_browser)
            if resolved.get("ok"):
                try:
                    opus_packets = transcode_audio_to_opus_packets(resolved["audio_url"], sample_rate=24000, frame_duration_ms=60)
                    if opus_packets:
                        with self._lock:
                            self._state.update({
                                "active": True,
                                "source": "douyin",
                                "media_type": "music",
                                "target": "robot",
                                "status": "playing",
                                "title": resolved.get("title") or title,
                                "query": query,
                                "category": "",
                                "category_label": "抖音音乐（机器人播放）",
                                "url": resolved.get("webpage_url") or douyin_url,
                                "video_id": "",
                                "playlist": [],
                                "playlist_index": 0,
                            })
                            self._emit_command("status", {"target": "robot"})
                        return {
                            "ok": True,
                            "target": "robot",
                            "source": "douyin",
                            "media_type": "music",
                            "title": resolved.get("title") or title,
                            "url": resolved.get("webpage_url") or douyin_url,
                            "opus_packets": opus_packets,
                            "message": f"已从抖音网页版解析《{resolved.get('title') or title}》音频，即将通过机器人喇叭播放。",
                        }
                except Exception as e:
                    logger.warning("抖音音频转码失败，回退浏览器播放: %s", e)
            else:
                logger.info("抖音音频流解析不可用 (%s)，回退到电脑浏览器抖音网页版", resolved.get("error"))

            # 优雅回退到电脑浏览器抖音网页版
            fallback_note = f"（机器人直出音频未就绪：{resolved.get('error', '转码失败')}，已自动改用电脑浏览器抖音网页版播放）"
            res = self._open_douyin_in_browser(title, query, media_type, douyin_url, dy_cfg)
            res["fallback"] = True
            res["message"] = res["message"] + fallback_note
            return res

        # 模式 2：电脑浏览器直接打开抖音网页版
        return self._open_douyin_in_browser(title, query, media_type, douyin_url, dy_cfg)

    def _open_douyin_in_browser(self, title, query, media_type, douyin_url, dy_cfg):
        browser_mode = dy_cfg.get("browser_mode", "system")
        opened = False
        if browser_mode == "system":
            try:
                webbrowser.open(douyin_url)
                opened = True
            except Exception as e:
                logger.warning("打开系统浏览器失败: %s", e)

        label = "抖音电影" if media_type == "movie" else "抖音音乐"
        with self._lock:
            self._state.update({
                "active": True,
                "source": "douyin",
                "media_type": media_type,
                "target": "browser",
                "status": "playing",
                "title": title,
                "query": query,
                "category": "",
                "category_label": label,
                "url": douyin_url,
                "video_id": "",
                "playlist": [],
                "playlist_index": 0,
            })
            self._emit_command("open_douyin", {"url": douyin_url, "title": title, "media_type": media_type})

        action_txt = "已在电脑浏览器打开抖音网页版" if opened else "已推送到控制面板媒体中心"
        return {
            "ok": True,
            "target": "browser",
            "source": "douyin",
            "media_type": media_type,
            "title": title,
            "url": douyin_url,
            "opened_browser": opened,
            "message": f"{action_txt}搜索并播放{label}《{title}》。",
        }

    def play_nas(self, query: str = "", category: str = "", video_id: str = ""):
        """播放 NAS 视频库中的视频（支持学习类/电影类筛选与播放列表连播）"""
        lib = get_nas_library()
        cfg = get_ai_config_manager().get()
        nas_cfg = cfg.get("nas", {})
        play_mode = nas_cfg.get("play_mode", "web")

        video = None
        playlist = []
        if video_id:
            video = lib.get_video(video_id)
            if video:
                playlist = lib.get_playlist_for_category(video["category"])
        else:
            video, playlist = lib.search_best(query=query, category=category)

        if not video:
            cat_norm = normalize_category(category)
            cat_txt = CATEGORY_LABELS.get(cat_norm, "")
            if not nas_cfg.get("sources"):
                return {
                    "ok": False,
                    "error": "尚未在控制面板配置 NAS 视频目录，请先在「NAS 视频库」添加学习类或电影类文件夹。",
                }
            return {
                "ok": False,
                "error": f"在 NAS {cat_txt}视频库中没有找到匹配「{query}」的视频。",
            }

        idx = 0
        for i, item in enumerate(playlist):
            if item["id"] == video["id"]:
                idx = i
                break

        # 若系统模式或浏览器不支持该封装格式且无转码，走系统默认播放器
        effective_mode = play_mode
        if play_mode == "system":
            res = lib.open_in_system_player(video["id"])
            if not res.get("ok"):
                return res
            player_url = ""
        else:
            player_url = f"http://localhost:{self._panel_port}/player?source=nas&id={video['id']}"
            if not self.is_web_player_connected():
                try:
                    webbrowser.open(player_url)
                except Exception as e:
                    logger.warning("自动打开 NAS 网页播放器失败: %s", e)

        with self._lock:
            self._state.update({
                "active": True,
                "source": "nas",
                "media_type": "video",
                "target": effective_mode,
                "status": "playing",
                "title": video["title"],
                "query": query or video["title"],
                "category": video["category"],
                "category_label": video["category_label"],
                "url": player_url or video["stream_url"],
                "stream_url": video["stream_url"],
                "video_id": video["id"],
                "playlist": [{"id": p["id"], "title": p["title"], "category": p["category"], "category_label": p["category_label"]} for p in playlist],
                "playlist_index": idx,
            })
            self._emit_command("play_nas", {
                "video": video,
                "playlist_index": idx,
                "player_url": player_url,
            })

        return {
            "ok": True,
            "source": "nas",
            "target": effective_mode,
            "video": video,
            "player_url": player_url,
            "message": f"正在播放 NAS {video['category_label']}视频《{video['title']}》。",
        }

    def control_media(self, action: str):
        """控制当前播放状态：pause / resume / stop / next / prev"""
        act = (action or "").strip().lower()
        if act in ("play", "continue", "继续"):
            act = "resume"
        elif act in ("暂停",):
            act = "pause"
        elif act in ("停止", "关闭", "退出"):
            act = "stop"
        elif act in ("下一首", "下一个", "下一集"):
            act = "next"
        elif act in ("上一首", "上一个", "上一集"):
            act = "prev"

        if act == "stop":
            if self._robot_stop_cb:
                try:
                    self._robot_stop_cb()
                except Exception:
                    pass
            with self._lock:
                self._state["status"] = "stopped"
                self._state["active"] = False
                self._emit_command("stop")
            return {"ok": True, "action": "stop", "message": "已停止播放。"}

        if act in ("pause", "resume"):
            with self._lock:
                self._state["status"] = "paused" if act == "pause" else "playing"
                self._emit_command(act)
            return {
                "ok": True,
                "action": act,
                "message": "已暂停播放。" if act == "pause" else "已继续播放。",
            }

        if act in ("next", "prev"):
            with self._lock:
                pl = self._state.get("playlist") or []
                src = self._state.get("source")
                idx = self._state.get("playlist_index", 0)
            if src == "nas" and pl:
                new_idx = (idx + 1) % len(pl) if act == "next" else (idx - 1) % len(pl)
                return self.play_nas(video_id=pl[new_idx]["id"])
            return {"ok": False, "error": "当前播放列表没有可切换的上下一项。"}

        return {"ok": False, "error": f"不支持的控制指令: {action}"}


_media_service = None


def get_media_service():
    global _media_service
    if _media_service is None:
        _media_service = MediaService()
    return _media_service
