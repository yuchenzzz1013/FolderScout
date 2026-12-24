"""持久化的人脸数据库（SQLite）。

设计取舍：
- 每个视频最多保存 1 个可用人脸特征（512 维 float32）：优先取第一个合格人脸，
  到片尾仍没有时保留全片相对最好的可用人脸；不会用多帧平均替代；
- 多个视频的向量属于同一个文件夹；加载索引时按原版算法把它们聚合成一个文件夹
  代表向量（有优先档只用优先档，否则用兜底档），查询视频仍走原版多帧聚合；
- 磁盘身份优先使用 Windows 卷 GUID，盘符只用于显示，因此换盘符不会丢索引；
- 数据库放在本机 cache，移动磁盘断开后仍可查询，界面会标明离线；
- 更新按「磁盘 + 相对路径 + 大小 + 修改时间(ns)」比较，只处理新增或变化的视频。
"""

from __future__ import annotations

import ctypes
import os
import sqlite3
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import face as _face
from . import face_index as _face_index
from .scanner import list_drives, scan_folders

DB_FILENAME = "face_database.sqlite3"
SCHEMA_VERSION = 7
# 2 = 「优先合格 + 可用兜底」两档规则。旧库里被严格规则判为 no_face 的视频
# 在下一次增量更新时会自动重试；已入库的 ready 视频不受影响。
EXTRACTION_RULE_VERSION = 2
VIDEO_EXTS = (".mp4",)
# 名为“其他”或“集合”的文件夹及其子目录不写入数据库，也不参与任何搜索。
EXCLUDED_SEARCH_FOLDER_NAMES = frozenset({"其他", "集合"})
FOLDER_STATUSES = ("ready", "no_face", "failed")
STATUS_LABELS = {
    "ready": "可检索",
    "no_face": "未检出可用人脸",
    "failed": "处理失败",
}
VIDEO_STATUS_LABELS = {
    "ready": "已入库",
    "no_face": "未检出可用人脸",
    "failed": "处理失败",
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def is_excluded_search_path(rel_path: str) -> bool:
    """路径中任意一级目录名为“其他”时返回 True（整个子树不参与搜索）。"""
    parts = str(rel_path or "").replace("/", "\\").split("\\")
    return any(part.strip() in EXCLUDED_SEARCH_FOLDER_NAMES for part in parts if part)


def _path_is_protected(path: str, protected_paths: Sequence[str]) -> bool:
    norm = os.path.normcase(os.path.abspath(path))
    for item in protected_paths:
        base = os.path.normcase(os.path.abspath(item)).rstrip("\\/")
        if norm == base or norm.startswith(base + os.sep):
            return True
    return False


def cache_dir() -> str:
    """源码运行时为项目根目录/cache；打包后为 exe 同级目录/cache。"""
    override = os.environ.get("FOLDER_SCOUT_CACHE_DIR", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "cache")


def default_db_path() -> str:
    return os.path.join(cache_dir(), DB_FILENAME)


def _normalize_mount_root(root: str) -> str:
    root = os.path.abspath(root)
    if len(root) == 2 and root[1] == ":":
        root += "\\"
    if not root.endswith(("\\", "/")):
        root += os.sep
    return root


@dataclass(frozen=True)
class VolumeInfo:
    key: str
    root: str
    label: str = ""
    serial: str = ""
    filesystem: str = ""
    guid: str = ""


def volume_info(root: str) -> VolumeInfo:
    """读取卷身份。Windows 优先卷 GUID，其次卷序列号，最后才退回盘符。"""
    normalized = _normalize_mount_root(root)
    if os.name == "nt":
        try:
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            guid_buf = ctypes.create_unicode_buffer(260)
            get_guid = k32.GetVolumeNameForVolumeMountPointW
            get_guid.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
            get_guid.restype = wintypes.BOOL
            guid = guid_buf.value if get_guid(normalized, guid_buf, len(guid_buf)) else ""

            label_buf = ctypes.create_unicode_buffer(261)
            fs_buf = ctypes.create_unicode_buffer(261)
            serial = wintypes.DWORD(0)
            max_comp = wintypes.DWORD(0)
            flags = wintypes.DWORD(0)
            get_info = k32.GetVolumeInformationW
            get_info.argtypes = [
                wintypes.LPCWSTR,
                wintypes.LPWSTR,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                wintypes.LPWSTR,
                wintypes.DWORD,
            ]
            get_info.restype = wintypes.BOOL
            ok = bool(
                get_info(
                    normalized,
                    label_buf,
                    len(label_buf),
                    ctypes.byref(serial),
                    ctypes.byref(max_comp),
                    ctypes.byref(flags),
                    fs_buf,
                    len(fs_buf),
                )
            )
            label = label_buf.value if ok else ""
            filesystem = fs_buf.value if ok else ""
            serial_text = f"{serial.value:08X}" if ok else ""
            if guid:
                key = "guid:" + guid.lower()
            elif serial_text:
                key = f"serial:{serial_text}:{filesystem.casefold()}:{label.casefold()}"
            else:
                key = "path:" + os.path.normcase(normalized)
            return VolumeInfo(
                key=key,
                root=normalized,
                label=label,
                serial=serial_text,
                filesystem=filesystem,
                guid=guid,
            )
        except Exception:
            pass
    return VolumeInfo(
        key="path:" + os.path.normcase(normalized),
        root=normalized,
    )


def discover_mounted_volumes() -> Dict[str, VolumeInfo]:
    """只识别当前盘符的卷身份，不遍历文件。返回 volume_key -> VolumeInfo。"""
    result: Dict[str, VolumeInfo] = {}
    for root in list_drives():
        try:
            info = volume_info(root)
        except OSError:
            continue
        result.setdefault(info.key, info)
    return result


def relative_path(path: str, root: str) -> str:
    """转为相对卷根的路径，根目录本身是空串。"""
    try:
        rel = os.path.relpath(os.path.abspath(path), _normalize_mount_root(root))
    except ValueError:
        return os.path.abspath(path)
    if rel == ".":
        return ""
    return os.path.normpath(rel)


def resolve_folder_path(mount_point: str, rel_path: str) -> str:
    if not mount_point:
        return rel_path or "（路径未知）"
    if not rel_path:
        return mount_point
    return os.path.join(mount_point, rel_path)


def _display_time(value: Optional[str]) -> str:
    return (value or "").replace("T", " ")[:19]


@dataclass(frozen=True)
class FolderRow:
    id: int
    volume_id: int
    volume_key: str
    volume_label: str
    rel_path: str
    name: str
    path: str
    online: bool
    status: str
    videos_total: int
    videos_ready: int
    videos_no_face: int
    videos_failed: int
    face_count: int
    last_updated_at: str

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    @property
    def disk_label(self) -> str:
        return self.volume_label or "未命名磁盘"


@dataclass(frozen=True)
class VideoRow:
    id: int
    folder_id: int
    rel_path: str
    size: int
    status: str
    sampled_frames: int
    frame_time: Optional[float]
    confidence: Optional[float]
    sharpness: Optional[float]
    note: str
    indexed_at: str

    @property
    def status_label(self) -> str:
        return VIDEO_STATUS_LABELS.get(self.status, self.status)

    @property
    def name(self) -> str:
        return os.path.basename(self.rel_path)


@dataclass(frozen=True)
class VolumeRow:
    id: int
    key: str
    label: str
    mount_point: str
    online: bool
    serial: str
    filesystem: str
    folder_count: int
    ready_folder_count: int
    vector_count: int
    video_count: int
    last_seen_at: Optional[str]
    last_build_at: Optional[str]

    @property
    def display_name(self) -> str:
        return self.label or "未命名磁盘"


@dataclass(frozen=True)
class KeywordFolderRow:
    """顶部关键词搜索使用的一条文件夹记录。"""

    id: int
    volume_key: str
    volume_label: str
    rel_path: str
    name: str
    path: str
    online: bool


@dataclass(frozen=True)
class FolderPairMatch:
    similarity: float
    folder_a: FolderRow
    folder_b: FolderRow


@dataclass(frozen=True)
class DatabaseStats:
    folder_count: int = 0
    ready_folders: int = 0
    no_face_folders: int = 0
    failed_folders: int = 0
    video_count: int = 0
    ready_videos: int = 0
    no_face_videos: int = 0
    failed_videos: int = 0
    vector_count: int = 0
    volume_count: int = 0
    online_volumes: int = 0
    database_bytes: int = 0
    last_updated_at: Optional[str] = None


@dataclass
class FaceIndexSnapshot:
    """从数据库加载的一份可检索快照。folder_ids 是 SQLite 里的文件夹 id。"""

    folder_ids: List[int] = field(default_factory=list)
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 512), dtype=np.float32))
    folders: Dict[int, FolderRow] = field(default_factory=dict)

    def display(self, folder_id: int) -> Optional[FolderRow]:
        return self.folders.get(folder_id)


@dataclass
class UpdateReport:
    volume_label: str = ""
    root: str = ""
    folders_added: int = 0
    folders_updated: int = 0
    folders_unchanged: int = 0
    folders_removed: int = 0
    videos_added: int = 0
    videos_updated: int = 0
    videos_removed: int = 0
    videos_skipped: int = 0
    videos_ready: int = 0
    videos_no_face: int = 0
    videos_failed: int = 0
    incomplete: bool = False
    elapsed_seconds: float = 0.0
    note: str = ""
    errors: List[str] = field(default_factory=list)

    def summary(self) -> str:
        base = (
            f"新增视频 {self.videos_added}，更新视频 {self.videos_updated}，"
            f"未变化跳过 {self.videos_skipped}，移除记录 {self.videos_removed}；"
            f"本次入库 {self.videos_ready} 个视频人脸，未检出 {self.videos_no_face}，"
            f"失败 {self.videos_failed}。"
        )
        if self.incomplete:
            base += " 任务已停止，本次未清理缺失记录，下次增量更新会接着处理。"
        if self.note:
            base += " " + self.note
        if self.errors:
            base += " 错误：" + "；".join(self.errors)
        return base


@dataclass
class KeywordIndexReport:
    root: str = ""
    label: str = ""
    folder_count: int = 0
    completed: bool = True
    scan_errors: int = 0
    error: str = ""


def _video_count_from_rows(row: sqlite3.Row) -> Tuple[int, int, int, int]:
    return (
        int(row["total"] or 0),
        int(row["ready"] or 0),
        int(row["no_face"] or 0),
        int(row["failed"] or 0),
    )


class FaceDatabase:
    """每次调用使用短连接，WAL 允许界面读取与后台建库同时进行。"""

    def __init__(self, path: Optional[str] = None):
        self.path = os.path.abspath(path or default_db_path())
        self._schema_lock = threading.Lock()
        self._initialized = False
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._schema_lock:
            if self._initialized:
                return
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=15.0)
            try:
                conn.execute("PRAGMA busy_timeout = 15000")
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("PRAGMA foreign_keys = ON")
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                if version not in (0, 1, 2, 3, 4, 5, 6, SCHEMA_VERSION):
                    raise RuntimeError(
                        f"人脸数据库版本 {version} 与当前程序要求的版本 {SCHEMA_VERSION} 不兼容"
                    )
                if version == 0:
                    self._create_schema(conn)
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    conn.commit()
                elif version in (1, 2, 3, 4, 5, 6):
                    if version == 1:
                        # v1 的 videos 没有规则版本。先全部视为规则 1，只自动重试
                        # status=no_face 的旧记录；已有向量不会因为升级失效。
                        conn.execute(
                            "ALTER TABLE videos ADD COLUMN rule_version "
                            "INTEGER NOT NULL DEFAULT 1"
                        )
                    if version <= 2:
                        # v3 增加 quality_tier，加载索引时优先使用 qualified 向量；
                        # v2 的兜底记录在 note 里有标记，迁移时还原档位，已入库向量不丢失。
                        conn.execute(
                            "ALTER TABLE videos ADD COLUMN quality_tier "
                            "TEXT NOT NULL DEFAULT 'qualified'"
                        )
                        conn.execute(
                            "UPDATE videos SET quality_tier='usable' "
                            "WHERE note LIKE '%未达到优先质量门槛%'"
                        )
                    if version <= 3:
                        # v4 增加文件夹关键词索引，顶部搜索直接查数据库，不再需要先扫描磁盘。
                        self._create_keyword_schema(conn)
                        # 旧库已有的人脸文件夹先作为关键词索引种子，升级后立即可搜；
                        # 下次“建立 / 增量更新”会补齐整块磁盘的全部文件夹路径。
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO keyword_folders
                                (volume_id, rel_path, name, updated_at)
                            SELECT volume_id, rel_path, name, last_updated_at FROM folders
                            """
                        )
                    if version <= 5:
                        # v5/v6：名为“其他”或“集合”的文件夹及其子目录不写入数据库。
                        # 旧库里的相关记录在这里清理；只删数据库记录，不动磁盘文件。
                        self._purge_excluded_folders(conn)
                    if version <= 6:
                        # v7：旧库里的人脸文件夹先写入关键词索引，修复此前因扫描错误
                        # 导致关键词表一直停留在旧种子、文本搜索不到的问题。
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO keyword_folders
                                (volume_id, rel_path, name, updated_at)
                            SELECT volume_id, rel_path, name, last_updated_at FROM folders
                            """
                        )
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    conn.commit()
            finally:
                conn.close()
            self._initialized = True

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS volumes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                volume_key TEXT NOT NULL UNIQUE,
                label TEXT NOT NULL DEFAULT '',
                serial TEXT NOT NULL DEFAULT '',
                filesystem TEXT NOT NULL DEFAULT '',
                guid TEXT NOT NULL DEFAULT '',
                mount_point TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_seen_at TEXT,
                last_build_at TEXT
            );
            CREATE TABLE IF NOT EXISTS folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                volume_id INTEGER NOT NULL REFERENCES volumes(id) ON DELETE CASCADE,
                rel_path TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ready',
                videos_total INTEGER NOT NULL DEFAULT 0,
                videos_ready INTEGER NOT NULL DEFAULT 0,
                videos_no_face INTEGER NOT NULL DEFAULT 0,
                videos_failed INTEGER NOT NULL DEFAULT 0,
                face_count INTEGER NOT NULL DEFAULT 0,
                last_updated_at TEXT NOT NULL,
                UNIQUE(volume_id, rel_path)
            );
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
                rel_path TEXT NOT NULL,
                size INTEGER NOT NULL DEFAULT 0,
                mtime_ns INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'failed',
                sampled_frames INTEGER NOT NULL DEFAULT 0,
                frame_time REAL,
                confidence REAL,
                sharpness REAL,
                note TEXT NOT NULL DEFAULT '',
                indexed_at TEXT NOT NULL,
                rule_version INTEGER NOT NULL DEFAULT 2,
                quality_tier TEXT NOT NULL DEFAULT '',
                UNIQUE(folder_id, rel_path)
            );
            CREATE TABLE IF NOT EXISTS face_vectors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
                video_id INTEGER NOT NULL UNIQUE REFERENCES videos(id) ON DELETE CASCADE,
                vector BLOB NOT NULL,
                dimension INTEGER NOT NULL DEFAULT 512,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_folders_volume ON folders(volume_id);
            CREATE INDEX IF NOT EXISTS idx_folders_status ON folders(status);
            CREATE INDEX IF NOT EXISTS idx_videos_folder ON videos(folder_id);
            CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
            CREATE INDEX IF NOT EXISTS idx_vectors_folder ON face_vectors(folder_id);
            """
        )
        FaceDatabase._create_keyword_schema(conn)

    @staticmethod
    def _create_keyword_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS keyword_folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                volume_id INTEGER NOT NULL REFERENCES volumes(id) ON DELETE CASCADE,
                rel_path TEXT NOT NULL,
                name TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(volume_id, rel_path)
            );
            CREATE INDEX IF NOT EXISTS idx_keyword_volume ON keyword_folders(volume_id);
            CREATE INDEX IF NOT EXISTS idx_keyword_name ON keyword_folders(name);
            """
        )

    @staticmethod
    def _purge_excluded_folders(conn: sqlite3.Connection) -> None:
        bad_folders = [
            int(row[0])
            for row in conn.execute("SELECT id, rel_path FROM folders").fetchall()
            if is_excluded_search_path(row[1])
        ]
        if bad_folders:
            conn.executemany("DELETE FROM folders WHERE id=?", [(fid,) for fid in bad_folders])
        bad_keyword_ids = [
            int(row[0])
            for row in conn.execute("SELECT id, rel_path FROM keyword_folders").fetchall()
            if is_excluded_search_path(row[1])
        ]
        if bad_keyword_ids:
            conn.executemany(
                "DELETE FROM keyword_folders WHERE id=?",
                [(row_id,) for row_id in bad_keyword_ids],
            )

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 15000")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------ 卷信息
    def upsert_volume(self, info: VolumeInfo, seen_at: Optional[str] = None) -> int:
        now = seen_at or _now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO volumes
                    (volume_key, label, serial, filesystem, guid, mount_point,
                     created_at, last_seen_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(volume_key) DO UPDATE SET
                    label=excluded.label, serial=excluded.serial,
                    filesystem=excluded.filesystem, guid=excluded.guid,
                    mount_point=excluded.mount_point, last_seen_at=excluded.last_seen_at
                """,
                (
                    info.key,
                    info.label,
                    info.serial,
                    info.filesystem,
                    info.guid,
                    info.root,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM volumes WHERE volume_key = ?", (info.key,)
            ).fetchone()
            return int(row["id"])

    def update_mounted_volumes(self, mounted: Mapping[str, VolumeInfo]) -> None:
        """只更新数据库中已有的卷，不会因为插上一个无关 U 盘就新增空记录。"""
        now = _now_iso()
        with self._connection() as conn:
            for info in mounted.values():
                conn.execute(
                    """
                    UPDATE volumes
                    SET label=?, serial=?, filesystem=?, guid=?, mount_point=?, last_seen_at=?
                    WHERE volume_key=?
                    """,
                    (
                        info.label,
                        info.serial,
                        info.filesystem,
                        info.guid,
                        info.root,
                        now,
                        info.key,
                    ),
                )

    def mark_volume_built(self, volume_id: int, built_at: Optional[str] = None) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE volumes SET last_build_at=? WHERE id=?",
                (built_at or _now_iso(), volume_id),
            )

    def remove_volumes(self, volume_ids: Sequence[int]) -> int:
        ids = [int(i) for i in volume_ids]
        if not ids:
            return 0
        marks = ",".join("?" for _ in ids)
        with self._connection() as conn:
            cur = conn.execute(f"DELETE FROM volumes WHERE id IN ({marks})", ids)
            return int(cur.rowcount)

    # ------------------------------------------------------------ 关键词数据库
    def replace_keyword_folders(
        self,
        volume_id: int,
        rel_paths: Iterable[str],
        updated_at: Optional[str] = None,
        prune: bool = True,
        root: Optional[str] = None,
        protected_paths: Optional[Sequence[str]] = None,
    ) -> int:
        """完整扫描成功后，用本次结果替换这块磁盘的关键词索引。"""
        now = updated_at or _now_iso()
        unique = list(dict.fromkeys(str(p) for p in rel_paths))
        with self._connection() as conn:
            label_row = conn.execute(
                "SELECT label FROM volumes WHERE id=?", (volume_id,)
            ).fetchone()
            label = (label_row["label"] if label_row else "") or "根目录"
            if prune:
                seen = set(unique)
                protected = list(protected_paths or [])
                stale_rows = conn.execute(
                    "SELECT id, rel_path FROM keyword_folders WHERE volume_id=?",
                    (volume_id,),
                ).fetchall()
                stale_ids = []
                for row in stale_rows:
                    if row["rel_path"] in seen:
                        continue
                    if (
                        root
                        and protected
                        and _path_is_protected(
                            resolve_folder_path(root, row["rel_path"]), protected
                        )
                    ):
                        continue
                    stale_ids.append(int(row["id"]))
                if stale_ids:
                    conn.executemany(
                        "DELETE FROM keyword_folders WHERE id=?",
                        [(row_id,) for row_id in stale_ids],
                    )
            rows = []
            for rel in unique:
                name = os.path.basename(rel.replace("/", "\\").rstrip("\\")) or label
                rows.append((volume_id, rel, name, now))
            conn.executemany(
                """
                INSERT INTO keyword_folders(volume_id, rel_path, name, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(volume_id, rel_path) DO UPDATE SET
                    name=excluded.name, updated_at=excluded.updated_at
                """,
                rows,
            )
            return len(unique)

    def keyword_index(
        self, mounted: Mapping[str, VolumeInfo]
    ) -> List[KeywordFolderRow]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT k.id, k.volume_id, k.rel_path, k.name, k.updated_at,
                       v.volume_key, v.label AS volume_label, v.mount_point
                FROM keyword_folders k JOIN volumes v ON v.id = k.volume_id
                ORDER BY k.id
                """
            ).fetchall()
        out = []
        for row in rows:
            info = mounted.get(row["volume_key"])
            online = info is not None
            root = info.root if online else row["mount_point"]
            path = resolve_folder_path(root, row["rel_path"])
            # 在线磁盘上已经删除的文件夹不再出现在文本搜索结果中；
            # 离线磁盘仍用数据库记录保留可搜索性。
            if online and not os.path.isdir(path):
                continue
            out.append(
                KeywordFolderRow(
                    id=int(row["id"]),
                    volume_key=row["volume_key"],
                    volume_label=row["volume_label"] or "",
                    rel_path=row["rel_path"],
                    name=row["name"],
                    path=path,
                    online=online,
                )
            )
        return out

    def search_keyword_folders(
        self,
        query: str,
        mounted: Mapping[str, VolumeInfo],
        limit: int = 50,
    ) -> List[Tuple[float, KeywordFolderRow]]:
        """把数据库中的文件夹路径按原规则匹配打分并返回 TopN。"""
        q = query.strip()
        if not q:
            return []
        rows = [
            r for r in self.keyword_index(mounted)
            if not is_excluded_search_path(r.rel_path)
        ]
        if not rows:
            return []
        from .matcher import prepare_paths, top_k

        prepared = prepare_paths([r.path for r in rows])
        by_object = {id(p): row for p, row in zip(prepared, rows)}
        ranked = top_k(prepared, q, max(1, int(limit)))
        return [
            (float(score), by_object[id(p)])
            for score, p in ranked
            if score > 0 and id(p) in by_object
        ]

    def find_similar_folder_pairs(
        self,
        mounted: Mapping[str, VolumeInfo],
        threshold: float = 0.6,
        max_results: int = 1000,
    ) -> List[FolderPairMatch]:
        """找出数据库代表向量相似度达到阈值的文件夹对（不包含自己）。"""
        snapshot = self.face_index(mounted)
        # 同人检查只比较当前在线且真实存在的文件夹，避免显示磁盘上已删除的旧名称。
        existing_positions = [
            idx
            for idx, fid in enumerate(snapshot.folder_ids)
            if snapshot.folders[fid].online
            and os.path.isdir(os.path.abspath(snapshot.folders[fid].path))
        ]
        n = len(existing_positions)
        if n < 2:
            return []
        matrix = snapshot.matrix[existing_positions]
        ids = [snapshot.folder_ids[idx] for idx in existing_positions]
        found: List[Tuple[float, int, int]] = []
        block = 256
        for start in range(0, n - 1, block):
            end = min(start + block, n - 1)
            sims = matrix[start:end] @ matrix[start:].T
            for local_i in range(end - start):
                tail = sims[local_i, local_i + 1 :]
                offsets = np.flatnonzero(tail >= threshold)
                i = start + local_i
                for offset in offsets:
                    j = start + local_i + 1 + int(offset)
                    found.append((float(tail[offset]), i, j))
        found.sort(key=lambda item: (-item[0], ids[item[1]], ids[item[2]]))
        limit = max(1, int(max_results))
        return [
            FolderPairMatch(
                similarity=score,
                folder_a=snapshot.folders[ids[i]],
                folder_b=snapshot.folders[ids[j]],
            )
            for score, i, j in found[:limit]
        ]

    # ------------------------------------------------------------ 写入
    def folder_states(self, volume_id: int) -> Dict[str, Dict[str, Any]]:
        """返回 {rel_path: {id, rel_path, videos: {rel_path: row}}}，供同步比较。"""
        with self._connection() as conn:
            folders = conn.execute(
                "SELECT id, rel_path FROM folders WHERE volume_id=?", (volume_id,)
            ).fetchall()
            states: Dict[str, Dict[str, Any]] = {}
            for folder in folders:
                videos = conn.execute(
                    """
                    SELECT id, rel_path, size, mtime_ns, status, note, rule_version
                    FROM videos WHERE folder_id=?
                    """,
                    (folder["id"],),
                ).fetchall()
                states[folder["rel_path"]] = {
                    "id": int(folder["id"]),
                    "rel_path": folder["rel_path"],
                    "videos": {v["rel_path"]: dict(v) for v in videos},
                }
            return states

    def create_folder(
        self,
        volume_id: int,
        rel_path: str,
        name: str,
        updated_at: Optional[str] = None,
    ) -> int:
        now = updated_at or _now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO folders (volume_id, rel_path, name, status, last_updated_at)
                VALUES (?, ?, ?, 'no_face', ?)
                ON CONFLICT(volume_id, rel_path) DO NOTHING
                """,
                (volume_id, rel_path, name, now),
            )
            row = conn.execute(
                "SELECT id FROM folders WHERE volume_id=? AND rel_path=?",
                (volume_id, rel_path),
            ).fetchone()
            return int(row["id"])

    def save_video_result(
        self,
        folder_id: int,
        rel_path: str,
        size: int,
        mtime_ns: int,
        extraction: Any,
    ) -> str:
        """保存一个视频的唯一结果（ready 或 no_face），并刷新文件夹统计。"""
        now = _now_iso()
        vector = getattr(extraction, "vector", None)
        status = "ready" if vector is not None else "no_face"
        note = str(getattr(extraction, "note", "") or "")
        quality_tier = str(getattr(extraction, "quality_tier", "") or "")
        if vector is not None:
            arr = np.asarray(vector, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            if not np.isfinite(norm) or norm <= 0 or arr.size != 512:
                status = "failed"
                note = "提取到的人脸特征无效"
                vector = None
            else:
                vector = (arr / norm).astype(np.float32)
        if status == "ready" and quality_tier not in ("qualified", "usable"):
            quality_tier = "qualified"
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO videos
                    (folder_id, rel_path, size, mtime_ns, status, sampled_frames,
                     frame_time, confidence, sharpness, note, indexed_at, rule_version,
                     quality_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(folder_id, rel_path) DO UPDATE SET
                    size=excluded.size, mtime_ns=excluded.mtime_ns,
                    status=excluded.status, sampled_frames=excluded.sampled_frames,
                    frame_time=excluded.frame_time, confidence=excluded.confidence,
                    sharpness=excluded.sharpness, note=excluded.note,
                    indexed_at=excluded.indexed_at, rule_version=excluded.rule_version,
                    quality_tier=excluded.quality_tier
                """,
                (
                    folder_id,
                    rel_path,
                    int(size),
                    int(mtime_ns),
                    status,
                    int(getattr(extraction, "sampled_frames", 0) or 0),
                    getattr(extraction, "frame_time", None),
                    getattr(extraction, "confidence", None),
                    getattr(extraction, "sharpness", None),
                    note,
                    now,
                    EXTRACTION_RULE_VERSION,
                    quality_tier,
                ),
            )
            video_id = int(
                conn.execute(
                    "SELECT id FROM videos WHERE folder_id=? AND rel_path=?",
                    (folder_id, rel_path),
                ).fetchone()["id"]
            )
            # 先清旧向量：变化的视频不能留下过期的人脸特征。
            conn.execute("DELETE FROM face_vectors WHERE video_id=?", (video_id,))
            if vector is not None:
                conn.execute(
                    """
                    INSERT INTO face_vectors
                        (folder_id, video_id, vector, dimension, created_at)
                    VALUES (?, ?, ?, 512, ?)
                    """,
                    (folder_id, video_id, vector.tobytes(), now),
                )
            self._refresh_folder_summary(conn, folder_id, now)
        return status

    def save_video_failure(
        self,
        folder_id: int,
        rel_path: str,
        size: int,
        mtime_ns: int,
        note: str,
    ) -> None:
        """只为新建失败记录使用；已有旧特征的视频读取失败时保留旧向量。"""
        now = _now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO videos
                    (folder_id, rel_path, size, mtime_ns, status, sampled_frames,
                     note, indexed_at, rule_version)
                VALUES (?, ?, ?, ?, 'failed', 0, ?, ?, ?)
                ON CONFLICT(folder_id, rel_path) DO UPDATE SET
                    size=excluded.size, mtime_ns=excluded.mtime_ns,
                    status='failed', sampled_frames=0, frame_time=NULL,
                    confidence=NULL, sharpness=NULL, note=excluded.note,
                    indexed_at=excluded.indexed_at, rule_version=excluded.rule_version,
                    quality_tier=''
                """,
                (
                    folder_id,
                    rel_path,
                    int(size),
                    int(mtime_ns),
                    note[:500],
                    now,
                    EXTRACTION_RULE_VERSION,
                ),
            )
            video_id = int(
                conn.execute(
                    "SELECT id FROM videos WHERE folder_id=? AND rel_path=?",
                    (folder_id, rel_path),
                ).fetchone()["id"]
            )
            conn.execute("DELETE FROM face_vectors WHERE video_id=?", (video_id,))
            self._refresh_folder_summary(conn, folder_id, now)

    @staticmethod
    def _refresh_folder_summary(
        conn: sqlite3.Connection, folder_id: int, now: str
    ) -> None:
        row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(status='ready'), 0) AS ready,
                   COALESCE(SUM(status='no_face'), 0) AS no_face,
                   COALESCE(SUM(status='failed'), 0) AS failed
            FROM videos WHERE folder_id=?
            """,
            (folder_id,),
        ).fetchone()
        total, ready, no_face, failed = _video_count_from_rows(row)
        face_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM face_vectors WHERE folder_id=?", (folder_id,)
            ).fetchone()[0]
        )
        if ready > 0:
            status = "ready"
        elif failed > 0:
            status = "failed"
        else:
            status = "no_face"
        conn.execute(
            """
            UPDATE folders SET status=?, videos_total=?, videos_ready=?,
                videos_no_face=?, videos_failed=?, face_count=?, last_updated_at=?
            WHERE id=?
            """,
            (status, total, ready, no_face, failed, face_count, now, folder_id),
        )

    def delete_videos(self, video_ids: Sequence[int]) -> int:
        ids = [int(i) for i in video_ids]
        if not ids:
            return 0
        marks = ",".join("?" for _ in ids)
        with self._connection() as conn:
            cur = conn.execute(f"DELETE FROM videos WHERE id IN ({marks})", ids)
            return int(cur.rowcount)

    def prune_missing_folders(
        self,
        volume_id: int,
        seen_rel_paths: Iterable[str],
        root: Optional[str] = None,
        protected_paths: Optional[Sequence[str]] = None,
    ) -> int:
        seen = set(seen_rel_paths)
        protected = list(protected_paths or [])
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id, rel_path FROM folders WHERE volume_id=?", (volume_id,)
            ).fetchall()
            gone = []
            for row in rows:
                if row["rel_path"] in seen:
                    continue
                if (
                    root
                    and protected
                    and _path_is_protected(
                        resolve_folder_path(root, row["rel_path"]), protected
                    )
                ):
                    continue
                gone.append(int(row["id"]))
            if gone:
                marks = ",".join("?" for _ in gone)
                conn.execute(f"DELETE FROM folders WHERE id IN ({marks})", gone)
            return len(gone)

    # ------------------------------------------------------------ 可视化读取
    def _folder_from_row(self, row: sqlite3.Row, mounted: Mapping[str, VolumeInfo]) -> FolderRow:
        key = row["volume_key"]
        info = mounted.get(key)
        online = info is not None
        root = info.root if info is not None else row["mount_point"]
        return FolderRow(
            id=int(row["id"]),
            volume_id=int(row["volume_id"]),
            volume_key=key,
            volume_label=row["volume_label"] or "",
            rel_path=row["rel_path"],
            name=row["name"],
            path=resolve_folder_path(root, row["rel_path"]),
            online=online,
            status=row["status"],
            videos_total=int(row["videos_total"] or 0),
            videos_ready=int(row["videos_ready"] or 0),
            videos_no_face=int(row["videos_no_face"] or 0),
            videos_failed=int(row["videos_failed"] or 0),
            face_count=int(row["face_count"] or 0),
            last_updated_at=row["last_updated_at"] or "",
        )

    _FOLDER_SELECT = """
        SELECT f.id, f.volume_id, f.rel_path, f.name, f.status,
               f.videos_total, f.videos_ready, f.videos_no_face,
               f.videos_failed, f.face_count, f.last_updated_at,
               v.volume_key, v.label AS volume_label, v.mount_point
        FROM folders f JOIN volumes v ON v.id = f.volume_id
    """

    def list_folders(
        self,
        mounted: Mapping[str, VolumeInfo],
        search: str = "",
        status: str = "",
        volume_id: Optional[int] = None,
        limit: int = 1000,
    ) -> List[FolderRow]:
        clauses: List[str] = []
        params: List[Any] = []
        q = search.strip()
        if q:
            escaped = q.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append(
                "(lower(f.name) LIKE ? ESCAPE '\\' OR lower(f.rel_path) LIKE ? ESCAPE '\\'"
                " OR lower(v.label) LIKE ? ESCAPE '\\')"
            )
            like = f"%{escaped}%"
            params.extend([like, like, like])
        if status in FOLDER_STATUSES:
            clauses.append("f.status = ?")
            params.append(status)
        if volume_id is not None:
            clauses.append("f.volume_id = ?")
            params.append(int(volume_id))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = self._FOLDER_SELECT + where + " ORDER BY f.name COLLATE NOCASE, f.id LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._folder_from_row(r, mounted) for r in rows]

    def folder_detail(
        self, folder_id: int, mounted: Mapping[str, VolumeInfo]
    ) -> Tuple[Optional[FolderRow], List[VideoRow]]:
        with self._connection() as conn:
            row = conn.execute(
                self._FOLDER_SELECT + " WHERE f.id = ?", (folder_id,)
            ).fetchone()
            if row is None:
                return None, []
            videos = conn.execute(
                """
                SELECT id, folder_id, rel_path, size, status, sampled_frames,
                       frame_time, confidence, sharpness, note, indexed_at
                FROM videos WHERE folder_id=? ORDER BY rel_path COLLATE NOCASE
                """,
                (folder_id,),
            ).fetchall()
        return self._folder_from_row(row, mounted), [
            VideoRow(
                id=int(v["id"]),
                folder_id=int(v["folder_id"]),
                rel_path=v["rel_path"],
                size=int(v["size"] or 0),
                status=v["status"],
                sampled_frames=int(v["sampled_frames"] or 0),
                frame_time=v["frame_time"],
                confidence=v["confidence"],
                sharpness=v["sharpness"],
                note=v["note"] or "",
                indexed_at=v["indexed_at"] or "",
            )
            for v in videos
        ]

    def list_volumes(self, mounted: Mapping[str, VolumeInfo]) -> List[VolumeRow]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT v.id, v.volume_key, v.label, v.mount_point, v.serial,
                       v.filesystem, v.last_seen_at, v.last_build_at,
                       COUNT(f.id) AS folder_count,
                       COALESCE(SUM(CASE WHEN f.status='ready' THEN 1 ELSE 0 END), 0)
                           AS ready_folder_count,
                       COALESCE(SUM(f.face_count), 0) AS vector_count,
                       COALESCE(SUM(f.videos_total), 0) AS video_count
                FROM volumes v LEFT JOIN folders f ON f.volume_id=v.id
                GROUP BY v.id ORDER BY v.label COLLATE NOCASE, v.id
                """
            ).fetchall()
        return [
            VolumeRow(
                id=int(r["id"]),
                key=r["volume_key"],
                label=r["label"] or "",
                mount_point=r["mount_point"] or "",
                online=r["volume_key"] in mounted,
                serial=r["serial"] or "",
                filesystem=r["filesystem"] or "",
                folder_count=int(r["folder_count"] or 0),
                ready_folder_count=int(r["ready_folder_count"] or 0),
                vector_count=int(r["vector_count"] or 0),
                video_count=int(r["video_count"] or 0),
                last_seen_at=r["last_seen_at"],
                last_build_at=r["last_build_at"],
            )
            for r in rows
        ]

    def stats(self, mounted: Mapping[str, VolumeInfo]) -> DatabaseStats:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS folder_count,
                       COALESCE(SUM(status='ready'), 0) AS ready_folders,
                       COALESCE(SUM(status='no_face'), 0) AS no_face_folders,
                       COALESCE(SUM(status='failed'), 0) AS failed_folders,
                       COALESCE(SUM(videos_total), 0) AS video_count,
                       COALESCE(SUM(videos_ready), 0) AS ready_videos,
                       COALESCE(SUM(videos_no_face), 0) AS no_face_videos,
                       COALESCE(SUM(videos_failed), 0) AS failed_videos,
                       COALESCE(SUM(face_count), 0) AS vector_count,
                       MAX(last_updated_at) AS last_updated_at
                FROM folders
                """
            ).fetchone()
            keys = [
                r["volume_key"]
                for r in conn.execute("SELECT volume_key FROM volumes").fetchall()
            ]
        size = 0
        for suffix in ("", "-wal", "-shm"):
            try:
                size += os.path.getsize(self.path + suffix)
            except OSError:
                pass
        return DatabaseStats(
            folder_count=int(row["folder_count"] or 0),
            ready_folders=int(row["ready_folders"] or 0),
            no_face_folders=int(row["no_face_folders"] or 0),
            failed_folders=int(row["failed_folders"] or 0),
            video_count=int(row["video_count"] or 0),
            ready_videos=int(row["ready_videos"] or 0),
            no_face_videos=int(row["no_face_videos"] or 0),
            failed_videos=int(row["failed_videos"] or 0),
            vector_count=int(row["vector_count"] or 0),
            volume_count=len(keys),
            online_volumes=sum(1 for key in keys if key in mounted),
            database_bytes=size,
            last_updated_at=row["last_updated_at"],
        )

    def face_index(self, mounted: Mapping[str, VolumeInfo]) -> FaceIndexSnapshot:
        """加载检索矩阵：每个文件夹一条代表向量。

        数据库仍按视频保存特征，但检索端恢复原版做法：先把同一文件夹的向量
        按平均相似度排序、去掉最差的 20%，再按排名倒数加权合成代表向量。
        文件夹只要有 qualified 视频就只用它们聚合；全是 usable 兜底时才用兜底向量。
        这样既保留逐视频更新能力，也避免单条过场人脸或低质量首帧主导检索。
        """
        with self._connection() as conn:
            select_sql = self._FOLDER_SELECT.replace(
                "SELECT f.id,",
                "SELECT b.vector, COALESCE(videos.quality_tier, '') AS quality_tier, f.id,",
                1,
            )
            rows = conn.execute(
                select_sql
                + """
                JOIN face_vectors b ON b.folder_id = f.id
                JOIN videos ON videos.id = b.video_id
                WHERE f.status = 'ready'
                ORDER BY f.id, b.id
                """
            ).fetchall()
        if not rows:
            return FaceIndexSnapshot()
        folders: Dict[int, FolderRow] = {}
        grouped: Dict[int, Dict[str, List[np.ndarray]]] = {}
        for row in rows:
            fid = int(row["id"])
            if is_excluded_search_path(row["rel_path"]):
                continue
            if fid not in folders:
                folder_row = self._folder_from_row(row, mounted)
                # 在线磁盘上已经不存在的目录不再参与搜索/归类；
                # 离线磁盘无法判断，仍保留数据库记录供离线检索。
                if folder_row.online and not os.path.isdir(os.path.abspath(folder_row.path)):
                    continue
                folders[fid] = folder_row
                grouped[fid] = {"qualified": [], "usable": []}
            try:
                vec = np.frombuffer(row["vector"], dtype=np.float32).reshape(-1)
            except Exception:
                continue
            if vec.size != 512:
                continue
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm <= 0:
                continue
            tier = "usable" if row["quality_tier"] == "usable" else "qualified"
            grouped[fid][tier].append((vec / norm).astype(np.float32))

        ids: List[int] = []
        reps: List[np.ndarray] = []
        for fid in folders:
            bucket = grouped[fid]
            chosen = bucket["qualified"] or bucket["usable"]
            if not chosen:
                continue
            representative = _face_index.aggregate_folder_vectors(np.vstack(chosen))
            if representative is None:
                continue
            norm = float(np.linalg.norm(representative))
            if not np.isfinite(norm) or norm <= 0:
                continue
            ids.append(fid)
            reps.append((representative / norm).astype(np.float32))
        if not reps:
            return FaceIndexSnapshot()
        # 只保留真正生成了代表向量的文件夹，避免 ids 和 matrix 行数不一致。
        folders = {fid: folders[fid] for fid in ids}
        matrix = np.vstack(reps).astype(np.float32)
        return FaceIndexSnapshot(folder_ids=ids, matrix=matrix, folders=folders)

    # ------------------------------------------------------------ 其他读取
    def volume_id_for_key(self, volume_key: str) -> Optional[int]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id FROM volumes WHERE volume_key=?", (volume_key,)
            ).fetchone()
            return int(row["id"]) if row else None

    def folder_count(self) -> int:
        with self._connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0])


def _extract_first_face(
    path: str,
    sample_fps: float,
    should_stop: Optional[Callable[[], bool]],
    on_progress: Optional[Callable[[int], None]],
) -> Any:
    return _face.first_valid_face(
        path,
        sample_fps=sample_fps,
        should_stop=should_stop,
        on_progress=on_progress,
    )


def refresh_keyword_index(
    root: str,
    db_path: Optional[str] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> KeywordIndexReport:
    """扫描卷内最深层含文件的文件夹并写入关键词数据库。

    停止、拔盘或扫描出现目录错误时不清理旧的关键词记录，避免误删。
    """
    db = FaceDatabase(db_path)
    stoppable = should_stop or (lambda: False)
    report = KeywordIndexReport()

    def progress(stage: str) -> None:
        if on_progress is not None:
            try:
                on_progress(0, 0, stage)
            except Exception:
                pass

    root = _normalize_mount_root(root)
    if not os.path.isdir(root):
        raise RuntimeError(f"磁盘不可用：{root}")
    info = volume_info(root)
    report.root = root
    report.label = info.label or root
    volume_id = db.upsert_volume(info)
    scan_errors: List[Tuple[str, str]] = []

    def on_error(path: str, exc: OSError) -> None:
        scan_errors.append((os.path.abspath(path), str(exc)))

    def on_scan_progress(found: int) -> None:
        progress(f"正在更新关键词索引：已发现 {found} 个文件夹")

    progress("正在扫描文件夹路径")
    paths = scan_folders(
        root,
        on_progress=on_scan_progress,
        should_stop=stoppable,
        progress_every=500,
        on_error=on_error,
        stop_at_first_file_folder=False,
    )
    report.scan_errors = len(scan_errors)
    if stoppable():
        report.completed = False
        return report

    try:
        still_info = volume_info(root)
    except Exception as exc:
        raise RuntimeError("扫描后无法确认磁盘身份，已保留原有关键词记录") from exc
    if not os.path.isdir(root) or still_info.key != info.key:
        raise RuntimeError("扫描期间磁盘已断开或更换，已保留原有关键词记录")

    rel_paths = [
        rel
        for rel in (relative_path(p, root) for p in paths)
        if not is_excluded_search_path(rel)
    ]
    # 有目录无法读取时仍写入已发现的文件夹；清理时只保护无法读取目录下的旧记录。
    protected = [path for path, _ in scan_errors]
    report.folder_count = db.replace_keyword_folders(
        volume_id, rel_paths, prune=True, root=root, protected_paths=protected
    )
    report.error = (
        f"{len(scan_errors)} 个目录无法读取，已保留这些目录下的旧关键词记录"
        if scan_errors
        else ""
    )
    progress(f"关键词索引已更新：{report.folder_count} 个文件夹")
    return report


def synchronize_root(
    root: str,
    db_path: Optional[str] = None,
    force: bool = False,
    sample_fps: float = _face.DATABASE_SAMPLE_FPS,
    extractor: Optional[Callable[..., Any]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> UpdateReport:
    """扫描一个卷并与数据库增量同步。

    - force=False：只提取新增/变化/上次失败的视频；
    - force=True：忽略签名，重建这个卷的所有视频；
    - 扫描完整成功时才删除已不存在的文件夹/视频记录；
    - 停止或读取失败时绝不清理记录，已有向量也不会被破坏。
    """
    started = datetime.now().timestamp()
    db = FaceDatabase(db_path)
    extractor = extractor or _extract_first_face
    stoppable = should_stop or (lambda: False)

    def progress(cur: int, total: int, stage: str) -> None:
        if on_progress is not None:
            try:
                on_progress(int(cur), int(total), stage)
            except Exception:
                pass

    root = _normalize_mount_root(root)
    if not os.path.isdir(root):
        raise RuntimeError(f"磁盘不可用：{root}")

    progress(0, 0, "正在识别移动磁盘")
    info = volume_info(root)
    volume_id = db.upsert_volume(info)
    report = UpdateReport(volume_label=info.label or root, root=root)

    scan_errors: List[Tuple[str, str]] = []

    def on_scan_error(path: str, exc: OSError) -> None:
        scan_errors.append((os.path.abspath(path), str(exc)))

    def on_scan_progress(found: int) -> None:
        progress(0, 0, f"正在查找视频文件夹：已发现 {found} 个")

    progress(0, 0, "正在扫描移动磁盘，只读查找 MP4 文件")
    items = _face_index.scan_video_folders(
        root,
        on_progress=on_scan_progress,
        should_stop=stoppable,
        progress_every=100,
        max_videos_per_folder=None,
        on_error=on_scan_error,
        stop_at_first_video_folder=False,
    )
    if stoppable():
        report.incomplete = True
        report.elapsed_seconds = datetime.now().timestamp() - started
        report.note = "扫描阶段停止，未修改缺失记录。"
        return report

    # 扫描途中拔盘/换盘：拒绝清理旧记录，避免把整块磁盘的索引误删。
    try:
        still_info = volume_info(root)
    except Exception as exc:
        raise RuntimeError("扫描后无法确认磁盘身份，已保留原有记录") from exc
    if not os.path.isdir(root) or still_info.key != info.key:
        raise RuntimeError("扫描期间磁盘已断开或更换，已保留原有记录")

    # “其他”及其子目录不装入人脸数据库；完整扫描结束后，
    # 这些目录若曾存在于旧库，也会因不在 seen_folders 中而被清理。
    items = [
        (folder, videos)
        for folder, videos in items
        if not is_excluded_search_path(relative_path(folder, root))
    ]
    total = len(items)
    progress(0, total, f"扫描完成，共 {total} 个含视频文件夹，开始逐视频检查")
    states = db.folder_states(volume_id)
    seen_folders: set[str] = set()

    for index, (folder, videos) in enumerate(items):
        if stoppable():
            report.incomplete = True
            break
        rel_folder = relative_path(folder, root)
        seen_folders.add(rel_folder)
        old_folder = states.get(rel_folder)
        folder_name = os.path.basename(rel_folder.rstrip("\\/")) or info.label or root
        if old_folder is None:
            folder_id = db.create_folder(volume_id, rel_folder, folder_name)
            report.folders_added += 1
            folder_touched = True
        else:
            folder_id = int(old_folder["id"])
            folder_touched = False
        old_videos: Dict[str, Dict[str, Any]] = (
            dict(old_folder["videos"]) if old_folder is not None else {}
        )
        old_by_key = {os.path.normcase(p): v for p, v in old_videos.items()}
        current_keys: set[str] = set()
        progress(index, total, f"正在处理 {index + 1}/{total}：{folder_name}")

        for video_path in videos:
            if stoppable():
                report.incomplete = True
                break
            rel_video = relative_path(video_path, root)
            key = os.path.normcase(rel_video)
            current_keys.add(key)
            old = old_by_key.get(key)
            try:
                st = os.stat(video_path)
                size, mtime_ns = int(st.st_size), int(st.st_mtime_ns)
            except OSError as exc:
                report.videos_failed += 1
                if old is None:
                    db.save_video_failure(folder_id, rel_video, 0, 0, f"无法读取文件信息：{exc}")
                folder_touched = True
                continue

            unchanged = (
                old is not None
                and not force
                and int(old.get("size") or 0) == size
                and int(old.get("mtime_ns") or 0) == mtime_ns
                and old.get("status") in ("ready", "no_face")
                # 已入库的旧向量继续有效；旧规则留下的 no_face 自动用新规则重检一次。
                and (
                    old.get("status") == "ready"
                    or int(old.get("rule_version") or 1) >= EXTRACTION_RULE_VERSION
                )
            )
            if unchanged:
                report.videos_skipped += 1
                continue

            def on_frames(n: int, _idx: int = index, _name: str = os.path.basename(rel_video)) -> None:
                progress(
                    _idx,
                    total,
                    f"正在处理 {_idx + 1}/{total}：{_name}（已检查 {n} 帧）",
                )

            try:
                result = extractor(
                    video_path,
                    sample_fps=sample_fps,
                    should_stop=stoppable,
                    on_progress=on_frames,
                )
            except InterruptedError:
                report.incomplete = True
                break
            except Exception as exc:
                report.videos_failed += 1
                folder_touched = True
                if old is None:
                    db.save_video_failure(
                        folder_id, rel_video, size, mtime_ns, f"读取视频失败：{exc}"
                    )
                # 已有旧特征时保留它：临时拔盘、文件占用等错误不应清掉旧索引。
                continue

            status = db.save_video_result(folder_id, rel_video, size, mtime_ns, result)
            folder_touched = True
            if old is None:
                report.videos_added += 1
            else:
                report.videos_updated += 1
            if status == "ready":
                report.videos_ready += 1
            elif status == "no_face":
                report.videos_no_face += 1
            else:
                report.videos_failed += 1

        if stoppable():
            report.incomplete = True
            break

        # 只有该文件夹完整扫描并处理完，才清理已不存在的视频记录。
        stale_ids = [
            int(v["id"])
            for key, v in old_by_key.items()
            if key not in current_keys
        ]
        if stale_ids:
            removed = db.delete_videos(stale_ids)
            report.videos_removed += removed
            folder_touched = True
        if old_folder is not None:
            # 已有文件夹即使没变化，也让统计以 videos 表为准（例如旧失败记录）。
            if folder_touched:
                with db._connection() as conn:
                    db._refresh_folder_summary(conn, folder_id, _now_iso())
                report.folders_updated += 1
            else:
                report.folders_unchanged += 1
        progress(index + 1, total, f"已完成 {index + 1}/{total} 个文件夹")

    if not report.incomplete:
        protected = [path for path, _ in scan_errors]
        report.folders_removed = db.prune_missing_folders(
            volume_id, seen_folders, root=root, protected_paths=protected
        )
        if scan_errors:
            report.note = (
                f"扫描时有 {len(scan_errors)} 个目录无法读取，已保留这些目录下的旧记录。"
            )
        db.mark_volume_built(volume_id)
    else:
        report.note = "任务已停止，本次未清理缺失记录，下次增量更新会接着处理。"

    report.elapsed_seconds = datetime.now().timestamp() - started
    return report
