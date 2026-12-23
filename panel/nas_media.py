"""
nas_media.py — NAS 视频库扫描、学习类/电影类自动归类、搜索与安全播放管理

支持：
- 多目录 NAS 挂载源（Windows UNC 路径 \\\\IP\\共享、盘符 Z:\\、Linux/macOS 挂载点 /mnt/nas）
- 分类体系：学习类 (study) / 电影类 (movie)，支持按目录固定分类、关键词智能自动归类及手动改类
- 模糊检索（支持中英文、目录名与文件名联合匹配）
- 本机系统播放器打开 / 面板内置 HTML5 视频流式播放（安全白名单校验，防止路径穿越）
"""

import hashlib
import logging
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time

from ai_config import get_ai_config_manager

logger = logging.getLogger("panel.nas_media")

VIDEO_EXTENSIONS = {
    ".mp4", ".m4v", ".webm", ".mov",
    ".mkv", ".avi", ".flv", ".ts", ".wmv", ".rmvb", ".mpg", ".mpeg",
}

BROWSER_NATIVE_EXTENSIONS = {".mp4", ".m4v", ".webm", ".mov"}

CATEGORY_LABELS = {
    "study": "学习类",
    "movie": "电影类",
}

CATEGORY_ALIASES = {
    "study": "study",
    "learning": "study",
    "edu": "study",
    "education": "study",
    "course": "study",
    "学习": "study",
    "学习类": "study",
    "课程": "study",
    "教育": "study",
    "科普": "study",
    "教学": "study",
    "movie": "movie",
    "movies": "movie",
    "film": "movie",
    "cinema": "movie",
    "video": "movie",
    "电影": "movie",
    "电影类": "movie",
    "影视": "movie",
    "大片": "movie",
    "动画": "movie",
}


def normalize_category(raw):
    if not raw:
        return ""
    key = str(raw).strip().lower()
    if key in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[key]
    for alias, cat in CATEGORY_ALIASES.items():
        if alias in key:
            return cat
    return ""


def _video_id_for_path(full_path):
    norm = os.path.normcase(os.path.normpath(full_path))
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _classify_video(source_category, rel_dir, filename, study_kws, movie_kws, override_cat=None):
    """判定视频属于 study（学习类）还是 movie（电影类）"""
    if override_cat in ("study", "movie"):
        return override_cat, "manual"
    if source_category in ("study", "movie"):
        return source_category, "source"

    dir_lower = (rel_dir or "").lower()
    name_lower = (filename or "").lower()

    study_score = 0
    movie_score = 0

    for kw in study_kws:
        k = str(kw).strip().lower()
        if not k:
            continue
        if k in dir_lower:
            study_score += 2
        if k in name_lower:
            study_score += 1

    for kw in movie_kws:
        k = str(kw).strip().lower()
        if not k:
            continue
        if k in dir_lower:
            movie_score += 2
        if k in name_lower:
            movie_score += 1

    if study_score > 0 and study_score >= movie_score:
        return "study", "auto"
    return "movie", "auto"


class NASMediaLibrary:
    def __init__(self):
        self._lock = threading.RLock()
        self._videos = []          # list[dict]
        self._by_id = {}           # id -> dict
        self._last_scan_ts = 0.0
        self._scan_errors = []

    def scan(self, force=False):
        """扫描所有已配置的 NAS 目录并构建学习类/电影类索引"""
        with self._lock:
            now = time.time()
            if not force and self._last_scan_ts > 0 and (now - self._last_scan_ts) < 30:
                return self.get_summary()

            cfg = get_ai_config_manager().get()
            nas_cfg = cfg.get("nas", {})
            sources = nas_cfg.get("sources", []) or []
            study_kws = nas_cfg.get("study_keywords", []) or []
            movie_kws = nas_cfg.get("movie_keywords", []) or []
            overrides = nas_cfg.get("category_overrides", {}) or {}

            videos = []
            by_id = {}
            errors = []

            for src in sources:
                if not isinstance(src, dict):
                    continue
                if src.get("enabled") is False:
                    continue
                raw_path = (src.get("path") or "").strip()
                if not raw_path:
                    continue
                src_name = (src.get("name") or os.path.basename(raw_path.rstrip("/\\")) or raw_path).strip()
                src_cat = src.get("category") or "auto"
                if src_cat not in ("study", "movie", "auto"):
                    src_cat = "auto"

                if not os.path.isdir(raw_path):
                    errors.append(f"路径不可访问或不存在: {raw_path}")
                    continue

                try:
                    for root, dirs, files in os.walk(raw_path):
                        # 跳过隐藏目录和群晖缩略图目录 @eaDir / #recycle
                        dirs[:] = sorted(
                            d for d in dirs
                            if not d.startswith(".") and d not in ("@eaDir", "#recycle", "$RECYCLE.BIN", "System Volume Information")
                        )
                        rel_dir = os.path.relpath(root, raw_path)
                        if rel_dir == ".":
                            rel_dir = ""

                        for fn in sorted(files):
                            if fn.startswith("."):
                                continue
                            ext = os.path.splitext(fn)[1].lower()
                            if ext not in VIDEO_EXTENSIONS:
                                continue
                            full_path = os.path.join(root, fn)
                            vid = _video_id_for_path(full_path)
                            if vid in by_id:
                                continue
                            try:
                                st = os.stat(full_path)
                                size_bytes = st.st_size
                                mtime = st.st_mtime
                            except OSError:
                                continue

                            cat, cat_by = _classify_video(
                                src_cat,
                                f"{src_name}/{rel_dir}",
                                fn,
                                study_kws,
                                movie_kws,
                                override_cat=overrides.get(vid),
                            )
                            title = os.path.splitext(fn)[0]
                            item = {
                                "id": vid,
                                "title": title,
                                "filename": fn,
                                "ext": ext,
                                "browser_native": ext in BROWSER_NATIVE_EXTENSIONS,
                                "category": cat,
                                "category_label": CATEGORY_LABELS.get(cat, cat),
                                "classified_by": cat_by,
                                "source_name": src_name,
                                "rel_dir": rel_dir.replace("\\", "/"),
                                "path": full_path,
                                "size_bytes": size_bytes,
                                "size_mb": round(size_bytes / (1024 * 1024), 1),
                                "mtime": int(mtime),
                            }
                            videos.append(item)
                            by_id[vid] = item
                except Exception as e:
                    errors.append(f"扫描 {raw_path} 失败: {e}")

            videos.sort(key=lambda x: (x["category"], x["rel_dir"], x["title"]))
            self._videos = videos
            self._by_id = by_id
            self._last_scan_ts = now
            self._scan_errors = errors
            logger.info("NAS 视频库扫描完成: 共 %d 个视频 (错误 %d)", len(videos), len(errors))
            return self.get_summary()

    def get_summary(self):
        with self._lock:
            study_cnt = sum(1 for v in self._videos if v["category"] == "study")
            movie_cnt = sum(1 for v in self._videos if v["category"] == "movie")
            return {
                "total": len(self._videos),
                "study_count": study_cnt,
                "movie_count": movie_cnt,
                "last_scan": int(self._last_scan_ts),
                "errors": list(self._scan_errors),
            }

    def list_videos(self, category="", query="", limit=200):
        with self._lock:
            if self._last_scan_ts == 0:
                self.scan(force=True)
            cat = normalize_category(category)
            items = self._videos
            if cat:
                items = [v for v in items if v["category"] == cat]
            if query and query.strip():
                scored = self._score_matches(items, query.strip())
                items = [v for _, v in scored]
            return [self._public_item(v) for v in items[:limit]]

    def search_best(self, query="", category=""):
        with self._lock:
            if self._last_scan_ts == 0:
                self.scan(force=True)
            cat = normalize_category(category)
            items = self._videos
            if cat:
                items = [v for v in items if v["category"] == cat]
            if not items:
                return None, []
            if not query or not query.strip():
                return self._public_item(items[0]), [self._public_item(v) for v in items[:50]]
            scored = self._score_matches(items, query.strip())
            if not scored:
                # 若指定分类中未命中，扩大到全库再搜一次
                if cat:
                    scored_all = self._score_matches(self._videos, query.strip())
                    if scored_all:
                        best = scored_all[0][1]
                        same_cat = [v for v in self._videos if v["category"] == best["category"]]
                        return self._public_item(best), [self._public_item(v) for v in same_cat[:50]]
                return None, []
            best = scored[0][1]
            same_cat = [v for v in self._videos if v["category"] == best["category"]]
            return self._public_item(best), [self._public_item(v) for v in same_cat[:50]]

    def get_video(self, video_id, include_path=False):
        with self._lock:
            if self._last_scan_ts == 0:
                self.scan(force=True)
            v = self._by_id.get(video_id)
            if not v:
                return None
            return dict(v) if include_path else self._public_item(v)

    def get_playlist_for_category(self, category=""):
        with self._lock:
            if self._last_scan_ts == 0:
                self.scan(force=True)
            cat = normalize_category(category)
            items = [v for v in self._videos if not cat or v["category"] == cat]
            return [self._public_item(v) for v in items[:100]]

    def set_video_category(self, video_id, new_category):
        cat = normalize_category(new_category)
        if cat not in ("study", "movie"):
            return {"ok": False, "error": "分类必须为 study（学习类）或 movie（电影类）"}
        mgr = get_ai_config_manager()
        cfg = mgr.get()
        overrides = dict(cfg.get("nas", {}).get("category_overrides", {}) or {})
        overrides[video_id] = cat
        mgr.update({"nas": {"category_overrides": overrides}})
        with self._lock:
            if video_id in self._by_id:
                self._by_id[video_id]["category"] = cat
                self._by_id[video_id]["category_label"] = CATEGORY_LABELS[cat]
                self._by_id[video_id]["classified_by"] = "manual"
        return {"ok": True, "id": video_id, "category": cat, "category_label": CATEGORY_LABELS[cat]}

    def open_in_system_player(self, video_id):
        v = self.get_video(video_id, include_path=True)
        if not v:
            return {"ok": False, "error": "视频不存在"}
        path = v["path"]
        if not os.path.isfile(path):
            return {"ok": False, "error": f"文件无法访问: {path}"}
        try:
            if sys.platform == "win32":
                os.startfile(path)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
            return {"ok": True, "video": self._public_item(v), "mode": "system"}
        except Exception as e:
            return {"ok": False, "error": f"打开系统播放器失败: {e}"}

    @staticmethod
    def guess_mime(path):
        ext = os.path.splitext(path)[1].lower()
        overrides = {
            ".mp4": "video/mp4",
            ".m4v": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".mkv": "video/x-matroska",
            ".avi": "video/x-msvideo",
            ".flv": "video/x-flv",
            ".ts": "video/mp2t",
        }
        if ext in overrides:
            return overrides[ext]
        mime, _ = mimetypes.guess_type(path)
        return mime or "application/octet-stream"

    @staticmethod
    def _public_item(v):
        return {
            "id": v["id"],
            "title": v["title"],
            "filename": v["filename"],
            "ext": v["ext"],
            "browser_native": v["browser_native"],
            "category": v["category"],
            "category_label": v["category_label"],
            "classified_by": v["classified_by"],
            "source_name": v["source_name"],
            "rel_dir": v["rel_dir"],
            "size_bytes": v["size_bytes"],
            "size_mb": v["size_mb"],
            "mtime": v["mtime"],
            "stream_url": f"/api/nas/stream?id={v['id']}",
        }

    @staticmethod
    def _score_matches(items, query):
        q = query.lower().strip()
        # 去除常见口语连接词，抽取关键词
        tokens = [t for t in re.split(r"[\s,，。、\-_/]+", q) if t]
        scored = []
        for v in items:
            title_l = v["title"].lower()
            dir_l = f"{v['source_name']} {v['rel_dir']}".lower()
            full_l = f"{title_l} {dir_l}"
            score = 0
            if q == title_l:
                score += 100
            elif q in title_l:
                score += 60
            elif q in full_l:
                score += 35
            for tok in tokens:
                if tok in title_l:
                    score += 20
                elif tok in dir_l:
                    score += 10
            # 单字重叠兜底（中文模糊匹配）
            if score == 0:
                chars = [c for c in q if "\u4e00" <= c <= "\u9fff" or c.isalnum()]
                if chars:
                    hit = sum(1 for c in set(chars) if c in title_l)
                    ratio = hit / max(len(set(chars)), 1)
                    if ratio >= 0.6:
                        score = int(ratio * 25)
            if score > 0:
                scored.append((score, v))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["title"]))
        return scored


_nas_lib = None


def get_nas_library():
    global _nas_lib
    if _nas_lib is None:
        _nas_lib = NASMediaLibrary()
    return _nas_lib
