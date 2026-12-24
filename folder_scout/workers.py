import os
import shutil
from typing import List

import numpy as np
from PySide6.QtCore import QThread, Signal

from . import face_database, face_index


def _safe_group_name(name: str, fallback: str = "未命名") -> str:
    text = "".join(
        "_" if (ch in '<>:"/\\|?*' or ord(ch) < 32) else ch for ch in str(name)
    )
    text = text.strip().rstrip(". ")
    return (text or fallback)[:150]


def _unique_destination(target_dir: str, filename: str) -> str:
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(target_dir, filename)
    index = 1
    while os.path.exists(candidate):
        candidate = os.path.join(target_dir, f"{stem} ({index}){ext}")
        index += 1
    return candidate


class WarmupWorker(QThread):
    """预热人脸模型。关键词搜索已直接查数据库，不再加载语义模型。"""

    done = Signal(bool, str)

    def __init__(self, with_face: bool = True):
        super().__init__()
        self.with_face = with_face

    def run(self):
        try:
            if not self.with_face:
                self.done.emit(True, "")
                return
            if not face_index.is_present():
                self.done.emit(False, "人脸模型文件不存在")
                return
            from . import face as face_mod

            face_mod.warmup()
            ok = face_mod.is_ready()
            err = "" if ok else (face_mod.get_load_error() or "未知错误")
            self.done.emit(ok, err)
        except Exception as exc:
            self.done.emit(False, str(exc))


class KeywordDbSearchWorker(QThread):
    """顶部搜索：直接查询本机 SQLite 文件夹关键词索引。"""

    done = Signal(int, str, list)  # generation, query, [(score, KeywordFolderRow)]
    error = Signal(int, str)

    def __init__(self, gen: int, query: str, db_path: str, limit: int = 50):
        super().__init__()
        self.gen = gen
        self.query = query
        self.db_path = db_path
        self.limit = limit

    def run(self):
        try:
            db = face_database.FaceDatabase(self.db_path)
            mounted = face_database.discover_mounted_volumes()
            db.update_mounted_volumes(mounted)
            results = db.search_keyword_folders(self.query, mounted, self.limit)
            self.done.emit(self.gen, self.query, results)
        except Exception as exc:
            self.error.emit(self.gen, str(exc))


class FaceDatabaseWorker(QThread):
    """按所选移动磁盘更新关键词索引和人脸数据库；人脸部分增量处理。"""

    progress = Signal(int, int, str)  # (cur, total, 阶段说明)
    done = Signal(object)  # UpdateReport
    error = Signal(str)

    def __init__(self, roots, db_path: str, force: bool = False):
        super().__init__()
        self.roots = [roots] if isinstance(roots, str) else list(roots)
        self.db_path = db_path
        self.force = force
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            total_report = face_database.UpdateReport()
            labels = []
            import time

            wall_start = time.monotonic()
            for root in self.roots:
                if self._stop:
                    total_report.incomplete = True
                    break
                self.progress.emit(0, 0, f"正在更新关键词索引 {root}")
                try:
                    keyword_part = face_database.refresh_keyword_index(
                        root,
                        db_path=self.db_path,
                        on_progress=lambda c, t, s: self.progress.emit(c, t, s),
                        should_stop=lambda: self._stop,
                    )
                except Exception as exc:
                    total_report.errors.append(f"{root} 关键词索引：{exc}")
                    total_report.incomplete = True
                    continue
                if not keyword_part.completed:
                    total_report.incomplete = True
                    if keyword_part.error:
                        total_report.errors.append(
                            f"{root} 关键词索引：{keyword_part.error}"
                        )
                    if self._stop:
                        break

                try:
                    part = face_database.synchronize_root(
                        root,
                        db_path=self.db_path,
                        force=self.force,
                        on_progress=lambda c, t, s: self.progress.emit(c, t, s),
                        should_stop=lambda: self._stop,
                    )
                except Exception as exc:  # 一个盘失败不丢掉其他盘已完成的更新
                    total_report.errors.append(f"{root}：{exc}")
                    total_report.incomplete = True
                    continue

                labels.append(part.volume_label)
                for name in (
                    "folders_added",
                    "folders_updated",
                    "folders_unchanged",
                    "folders_removed",
                    "videos_added",
                    "videos_updated",
                    "videos_removed",
                    "videos_skipped",
                    "videos_ready",
                    "videos_no_face",
                    "videos_failed",
                ):
                    setattr(
                        total_report,
                        name,
                        getattr(total_report, name) + getattr(part, name),
                    )
                total_report.incomplete = total_report.incomplete or part.incomplete
                if part.note and part.note not in total_report.note:
                    total_report.note = (total_report.note + " " + part.note).strip()
                total_report.errors.extend(part.errors)
            total_report.volume_label = "、".join(dict.fromkeys(labels))
            total_report.root = "、".join(self.roots)
            total_report.elapsed_seconds = time.monotonic() - wall_start
            self.done.emit(total_report)
        except Exception as exc:
            self.error.emit(str(exc))


class FolderClassifyWorker(QThread):
    """只处理所选文件夹直接包含的 MP4：逐个视频比对，移动到达标的 Top1 子文件夹。"""

    progress = Signal(int, int, str)
    done = Signal(int, object)  # generation, report dict
    error = Signal(int, str)

    def __init__(
        self, gen: int, folder: str, db_path: str, threshold: float = 0.6
    ):
        super().__init__()
        self.gen = gen
        self.folder = os.path.abspath(folder)
        self.db_path = db_path
        self.threshold = float(threshold)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        report = {
            "folder": self.folder,
            "threshold": self.threshold,
            "total": 0,
            "records": [],
            "moved": 0,
            "unmatched": 0,
            "failed": 0,
            "stopped": False,
            "note": "",
        }
        try:
            if any(
                part.strip() in face_database.EXCLUDED_SEARCH_FOLDER_NAMES
                for part in os.path.normpath(self.folder).split(os.sep)
                if part
            ):
                raise RuntimeError("所选文件夹在排除范围内")
            if not os.path.isdir(self.folder):
                raise RuntimeError("所选文件夹不存在")

            from . import face as face_mod

            face_mod.warmup()
            if not face_mod.is_ready():
                raise RuntimeError(face_mod.get_load_error() or "人脸模型未加载")

            db = face_database.FaceDatabase(self.db_path)
            mounted = face_database.discover_mounted_volumes()
            db.update_mounted_volumes(mounted)
            snapshot = db.face_index(mounted)
            if not snapshot.folder_ids:
                raise RuntimeError("人脸数据库为空")

            # 用数据库内的顺序生成稳定且不冲突的 Top1 子文件夹名。
            name_buckets = {}
            for fid in sorted(snapshot.folders):
                row = snapshot.folders[fid]
                base = _safe_group_name(row.name)
                name_buckets.setdefault(base, []).append(fid)
            target_names = {}
            for base, fids in name_buckets.items():
                for idx, fid in enumerate(fids):
                    target_names[fid] = base if idx == 0 else f"{base} ({idx + 1})"

            source_norm = os.path.normcase(os.path.abspath(self.folder))
            candidate_indices = [
                idx
                for idx, fid in enumerate(snapshot.folder_ids)
                if os.path.normcase(os.path.abspath(snapshot.folders[fid].path))
                != source_norm
            ]
            if not candidate_indices:
                raise RuntimeError("没有可匹配的其他文件夹")

            try:
                names = sorted(os.listdir(self.folder))
            except OSError as exc:
                raise RuntimeError(f"无法读取文件夹：{exc}") from exc
            videos = [
                os.path.join(self.folder, name)
                for name in names
                if os.path.isfile(os.path.join(self.folder, name))
                and os.path.splitext(name)[1].lower()
                in {ext.lower() for ext in face_index.VIDEO_EXTS}
            ]
            report["total"] = len(videos)
            total = len(videos)

            for index, video_path in enumerate(videos):
                if self._stop:
                    report["stopped"] = True
                    break
                base_name = os.path.basename(video_path)
                self.progress.emit(
                    index, total, f"正在匹配 {index + 1}/{total}：{base_name}"
                )

                def on_frames(n, _index=index, _name=base_name):
                    self.progress.emit(
                        _index,
                        total,
                        f"正在匹配 {_index + 1}/{total}：{_name}（已检查 {n} 帧）",
                    )

                try:
                    # 与直接搜索保持一致：每个视频取首个合格人脸，没有时用最佳可用人脸。
                    picked = face_mod.first_valid_face(
                        video_path,
                        should_stop=lambda: self._stop,
                        on_progress=on_frames,
                    )
                except InterruptedError:
                    report["stopped"] = True
                    break
                except Exception as exc:
                    report["failed"] += 1
                    report["records"].append(
                        {
                            "source": video_path,
                            "target": "",
                            "target_name": "",
                            "destination": "",
                            "similarity": None,
                            "status": "失败",
                            "detail": str(exc),
                        }
                    )
                    continue

                if picked is None or picked.vector is None:
                    report["unmatched"] += 1
                    report["records"].append(
                        {
                            "source": video_path,
                            "target": "",
                            "target_name": "",
                            "destination": "",
                            "similarity": None,
                            "status": "未识别",
                            "detail": picked.note if picked is not None else "",
                        }
                    )
                    continue

                vector = np.asarray(picked.vector, dtype=np.float32)
                norm = float(np.linalg.norm(vector))
                if norm <= 0:
                    report["unmatched"] += 1
                    report["records"].append(
                        {
                            "source": video_path,
                            "target": "",
                            "target_name": "",
                            "destination": "",
                            "similarity": None,
                            "status": "未识别",
                            "detail": "",
                        }
                    )
                    continue
                vector = vector / norm
                sims = snapshot.matrix[candidate_indices] @ vector
                best_pos = int(np.argmax(sims))
                best_sim = float(sims[best_pos])
                best_idx = candidate_indices[best_pos]
                best_fid = snapshot.folder_ids[best_idx]
                target_row = snapshot.folders[best_fid]
                group_name = target_names[best_fid]
                record = {
                    "source": video_path,
                    "target": target_row.path,
                    "target_name": group_name,
                    "destination": "",
                    "similarity": best_sim,
                    "status": "低于阈值",
                    "detail": "",
                }
                if best_sim < self.threshold:
                    report["unmatched"] += 1
                    report["records"].append(record)
                    continue

                try:
                    target_dir = os.path.join(self.folder, group_name)
                    os.makedirs(target_dir, exist_ok=True)
                    destination = _unique_destination(target_dir, base_name)
                    shutil.move(video_path, destination)
                    record["destination"] = destination
                    record["status"] = "已移动"
                    report["moved"] += 1
                except Exception as exc:
                    record["status"] = "失败"
                    record["detail"] = str(exc)
                    report["failed"] += 1
                report["records"].append(record)

            if self._stop:
                report["stopped"] = True
            self.done.emit(self.gen, report)
        except Exception as exc:
            self.error.emit(self.gen, str(exc))


class FolderSimilarityWorker(QThread):
    """检查数据库中各文件夹代表向量，找出可能属于同一个人的文件夹对。"""

    done = Signal(int, float, list)  # generation, threshold, [FolderPairMatch]
    error = Signal(int, str)

    def __init__(self, gen: int, db_path: str, threshold: float = 0.6):
        super().__init__()
        self.gen = gen
        self.db_path = db_path
        self.threshold = float(threshold)

    def run(self):
        try:
            db = face_database.FaceDatabase(self.db_path)
            mounted = face_database.discover_mounted_volumes()
            db.update_mounted_volumes(mounted)
            pairs = db.find_similar_folder_pairs(mounted, threshold=self.threshold)
            self.done.emit(self.gen, self.threshold, pairs)
        except Exception as exc:
            self.error.emit(self.gen, str(exc))


class FaceMatchWorker(QThread):
    """图片或视频查询 -> 人脸特征 -> 与数据库代表向量比对排序。"""

    done = Signal(int, list)  # (generation, [(相似度, 文件夹 id)])
    error = Signal(str)

    def __init__(
        self,
        gen: int,
        image_path: str,
        folders: List[object],
        mat,
        topn: int,
        min_sim: float = face_index.DEFAULT_MIN_SIM,
    ):
        super().__init__()
        self.gen = gen
        self.image_path = image_path
        self.folders = folders
        self.mat = mat
        self.topn = topn
        self.min_sim = min_sim

    def run(self):
        try:
            from . import face as face_mod

            vec = face_mod.media_to_embedding(self.image_path)
            if vec is None:
                if face_mod.is_video(self.image_path):
                    self.error.emit("这段视频里没有找到合格的人脸")
                else:
                    self.error.emit("这张图片里没有检测到人脸")
                return
            res = face_index.search(
                vec, self.folders, self.mat, self.topn, min_sim=self.min_sim
            )
            self.done.emit(self.gen, res)
        except Exception as exc:
            self.error.emit(str(exc))
