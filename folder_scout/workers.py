from typing import List

from PySide6.QtCore import QThread, Signal

from . import face_index, semantic
from .matcher import PreparedPath, prepare_paths, top_k
from .scanner import scan_folders


class ScanWorker(QThread):
    progress = Signal(int)
    done = Signal(list)
    error = Signal(str)

    def __init__(self, roots):
        super().__init__()
        # 兼容单盘调用：传 str 也能工作
        self.roots = [roots] if isinstance(roots, str) else list(roots)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            # 多盘串行扫描但共用一个结果列表，进度按总量累计，
            # 这样界面进度条不会在每个盘切换时归零。
            paths = []
            for root in self.roots:
                if self._stop:
                    break

                def _on_progress(n, _paths=paths):
                    self.progress.emit(len(_paths))

                found = scan_folders(
                    root,
                    on_progress=_on_progress,
                    should_stop=lambda: self._stop,
                )
                paths.extend(found)
            self.done.emit(paths)
        except Exception as e:
            self.error.emit(str(e))


class PrepareWorker(QThread):
    progress = Signal(int, int)
    done = Signal(list)

    def __init__(self, paths: List[str]):
        super().__init__()
        self.paths = paths

    def run(self):
        prepared = prepare_paths(self.paths, on_progress=self.progress.emit)
        self.done.emit(prepared)


class WarmupWorker(QThread):
    done = Signal(bool, str)

    def __init__(self, with_face: bool = True):
        super().__init__()
        self.with_face = with_face

    def run(self):
        try:
            semantic.warmup()
            ok = semantic.is_ready()
            err = "" if ok else (semantic.get_load_error() or "未知错误")
            if self.with_face and face_index.is_present():
                from . import face as face_mod

                face_mod.warmup()
            self.done.emit(ok, err)
        except Exception as e:
            self.done.emit(False, str(e))


class MatchWorker(QThread):
    done = Signal(int, list)  # (generation, results)

    def __init__(
        self,
        gen: int,
        query: str,
        prepared: List[PreparedPath],
        topn: int,
        use_semantic: bool = True,
        candidate_k: int = 300,
    ):
        super().__init__()
        self.gen = gen
        self.query = query
        self.prepared = prepared
        self.topn = topn
        self.use_semantic = use_semantic
        self.candidate_k = candidate_k

    def run(self):
        try:
            if self.use_semantic and semantic.is_available() and semantic.is_ready():
                # 候选池取比 TopN 更大的范围，交给语义分重排后再截断
                rules = top_k(self.prepared, self.query, max(self.topn, self.candidate_k))
                # 规则分为 0 表示连字面都不沾边，留着只会挤占语义重排的算力
                rules = [(s, p) for s, p in rules if s > 0]
                if not rules:
                    self.done.emit(self.gen, [])
                    return
                cands = [(s, p.raw) for s, p in rules]
                reranked = semantic.rerank(self.query, cands, self.topn)
                self.done.emit(self.gen, reranked)
            else:
                rules = top_k(self.prepared, self.query, self.topn)
                self.done.emit(self.gen, [(s, p.raw, None) for s, p in rules])
        except Exception:
            self.done.emit(self.gen, [])


class FaceIndexWorker(QThread):
    """视频模式：扫描各文件夹内的视频 -> 抽帧提特征 -> 建索引。"""

    progress = Signal(int, int, str)  # (cur, total, 阶段说明)
    done = Signal(list, object)  # (folders, matrix)
    error = Signal(str)

    def __init__(self, roots, cache_dir: str):
        super().__init__()
        self.roots = [roots] if isinstance(roots, str) else list(roots)
        self.cache_dir = cache_dir
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            items = []
            for root in self.roots:
                if self._stop:
                    break

                def _on_progress(n, _items=items):
                    self.progress.emit(len(_items), 0, "正在查找视频")

                found = face_index.scan_video_folders(
                    root,
                    on_progress=_on_progress,
                    should_stop=lambda: self._stop,
                )
                items.extend(found)

            if self._stop:
                self.done.emit([], None)
                return

            if not items:
                self.done.emit([], None)
                return

            self.progress.emit(
                0, len(items), f"正在抽取视频帧特征（共 {len(items)} 个文件夹）"
            )
            folders, mat = face_index.build_embeddings(
                items,
                self.cache_dir,
                on_progress=lambda c, t: self.progress.emit(c, t, "正在抽取视频帧特征"),
                should_stop=lambda: self._stop,
            )
            self.done.emit(folders, mat)
        except Exception as e:
            self.error.emit(str(e))


class FaceMatchWorker(QThread):
    """图片模式：查询图 -> 特征 -> 与索引比对排序。"""

    done = Signal(int, list)  # (generation, [(相似度, 路径)])
    error = Signal(str)

    def __init__(
        self,
        gen: int,
        image_path: str,
        folders: List[str],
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

            # 图片走单张检测；mp4 走抽帧 + 多帧聚合
            vec = face_mod.media_to_embedding(self.image_path)
            if vec is None:
                if face_mod.is_video(self.image_path):
                    self.error.emit("这段视频里没有检测到人脸")
                else:
                    self.error.emit("这张图片里没有检测到人脸")
                return
            res = face_index.search(
                vec, self.folders, self.mat, self.topn, min_sim=self.min_sim
            )
            self.done.emit(self.gen, res)
        except Exception as e:
            self.error.emit(str(e))