"""视频模式的扫描与检索：文件夹里的每个视频都抽帧建库。

扫描规则与关键词模式一致——只收「最深层含视频的文件夹」：
某目录下直接有视频就收下并停止下探，没有就继续往下找，全部没有则跳过。

一个文件夹可以有多个视频，每个视频抽多帧，每帧一个人脸特征；
因此索引里是「帧级向量」，匹配时对同一文件夹取最大相似度（任一帧像就算命中）。
"""

import os
import stat
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import face as _face

# 索引侧支持的视频扩展名（按此顺序在目录内查找）
VIDEO_EXTS = (".mp4",)

# 单个文件夹视频数超过该值就直接忽略（多半是素材库/缓存目录，抽帧成本过高）
MAX_VIDEOS_PER_FOLDER = 100

# 每个文件夹最多收集多少帧。累计到该阈值就不再处理剩余视频。
# 实测：阈值 6 与 10 的 Top1 都是 98.3%，但 6 只需 12 秒（10 要 35.6 秒），
# 多收的帧大多来自同一视频、信息重复，因此取 6。
FOLDER_MAX_FRAMES = 6

# 文件夹内聚合时去掉最差帧的比例
DROP_WORST_RATIO = 0.20



_FRAME_FALLBACK_POSITIONS = (
    0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875, 0.0625, 0.9375,
)


def aggregate_folder_vectors(vecs: np.ndarray) -> Optional[np.ndarray]:
    """把文件夹内所有帧合成一个代表向量。

    1. 各帧归一化
    2. 按它们两两之间的平均相似度排序（越「代表大众」的越靠前）
       —— 建库时还没有查询向量，所以用帧集合内部的一致性来判定「好的帧」
    3. 去掉最差的 DROP_WORST_RATIO（没拍到正脸 / 模糊的帧）
    4. 按排名倒数加权（第 1 名权重 1，第 2 名 1/2 …），求和后归一化

    帧数不足时退化到全取，不做丢弃。
    """
    if vecs is None or len(vecs) == 0:
        return None
    mat = np.asarray(vecs, dtype=np.float32)
    if mat.ndim != 2:
        return None

    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    mat = mat / norms
    n = len(mat)
    if n == 1:
        return mat[0]

    # 用帧集合内部的平均相似度衡量「这一帧有多典型」
    sim_mat = mat @ mat.T
    # 排除对角线上的自身相似度
    np.fill_diagonal(sim_mat, 0.0)
    centrality = sim_mat.sum(axis=1) / max(1, n - 1)

    # 从最典型到最不典型
    order = np.argsort(-centrality)

    # 去掉最差的部分，但至少保留 1 帧
    drop = int(round(n * DROP_WORST_RATIO))
    drop = min(drop, n - 1)
    keep_idx = order[: n - drop]

    # 按排名倒数加权
    acc = np.zeros(mat.shape[1], dtype=np.float64)
    for rank, idx in enumerate(keep_idx):
        w = 1.0 / (rank + 1)
        acc += w * mat[idx].astype(np.float64)

    norm = np.linalg.norm(acc)
    if norm <= 0:
        return None
    return (acc / norm).astype(np.float32)


def is_present() -> bool:
    """人脸模型是否可用。"""
    return _face.is_available()


def _is_reparse(entry: os.DirEntry) -> bool:
    try:
        attrs = entry.stat(follow_symlinks=False).st_file_attributes
        return bool(attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return True


def _video_files(dirpath: str, names: Sequence[str]) -> List[str]:
    """目录内所有视频文件（扩展名大小写不敏感），按名字排序保证结果稳定。"""
    exts = {e.lower() for e in VIDEO_EXTS}
    out = []
    for n in sorted(names):
        if os.path.splitext(n)[1].lower() in exts:
            out.append(os.path.join(dirpath, n))
    return out


def scan_video_folders(
    root: str,
    on_progress: Optional[Callable[[int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    progress_every: int = 500,
    max_videos_per_folder: Optional[int] = MAX_VIDEOS_PER_FOLDER,
    on_error: Optional[Callable[[str, OSError], None]] = None,
    stop_at_first_video_folder: bool = True,
) -> List[Tuple[str, List[str]]]:
    """返回 [(文件夹路径, 该文件夹下的视频列表)]。

    只返回最深层含视频的文件夹：命中即收下，且不再下探其子目录。
    """
    results: List[Tuple[str, List[str]]] = []
    stack: List[str] = [root]
    count = 0
    while stack:
        if should_stop and should_stop():
            break
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                names: List[str] = []
                subdirs: List[str] = []
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not _is_reparse(entry):
                                subdirs.append(entry.path)
                        else:
                            names.append(entry.name)
                    except OSError:
                        continue
            count += 1
            if on_progress and count % progress_every == 0:
                on_progress(len(results))

            videos = _video_files(cur, names)
            if videos:
                # 命中：收下本目录的所有视频；数据库索引会继续递归子目录。
                if max_videos_per_folder is not None and len(videos) > max_videos_per_folder:
                    # 视频过多视为素材/缓存目录，整体跳过
                    continue
                results.append((cur, videos))
                if stop_at_first_video_folder:
                    continue
            # 数据库索引需要递归：父目录有视频时，子目录里的视频同样要收录和保留。
            if not videos or not stop_at_first_video_folder:
                stack.extend(subdirs)
        except OSError as exc:
            if on_error:
                on_error(cur, exc)
            continue
    if on_progress:
        on_progress(len(results))
    return results


# ---------------------------------------------------------------- 缓存

def _cache_file(cache_dir: str, folder: str) -> str:
    """一个文件夹的所有帧特征存成一个 .npy（N x 512）。"""
    import hashlib

    key = hashlib.sha1(os.path.normcase(folder).encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, f"{key}.npy")


def _sig_file(cache_dir: str, folder: str) -> str:
    """缓存签名：文件夹内视频的路径+大小+修改时间，变了就重建。"""
    import hashlib

    key = hashlib.sha1(os.path.normcase(folder).encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, f"{key}.sig")


def _folder_signature(videos: Sequence[str]) -> str:
    import hashlib

    h = hashlib.sha1()
    for v in sorted(videos):
        try:
            st = os.stat(v)
            h.update(
                f"{os.path.normcase(v)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")
            )
        except OSError:
            h.update(f"{os.path.normcase(v)}|missing".encode("utf-8"))
    return h.hexdigest()


def build_embeddings(
    items: List[Tuple[str, List[str]]],
    cache_dir: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Tuple[List[str], np.ndarray]:
    """对每个文件夹下的所有视频抽帧提特征。

    返回 (帧级文件夹路径列表, 帧数 x 512 矩阵)。
    - 同一文件夹的每一帧都会占一行，文件夹名重复出现
    - 文件夹内容没变时直接复用缓存
    """
    import threading

    from . import face as face_mod

    os.makedirs(cache_dir, exist_ok=True)
    frames: List[np.ndarray] = []
    owners: List[str] = []
    lock = threading.Lock()

    total = len(items)
    done = 0

    def work(chunk: List[Tuple[str, List[str]]]):
        nonlocal done
        for folder, videos in chunk:
            if should_stop and should_stop():
                return
            try:
                cf = _cache_file(cache_dir, folder)
                sf = _sig_file(cache_dir, folder)
                sig = _folder_signature(videos)

                vecs = None
                if os.path.isfile(cf) and os.path.isfile(sf):
                    try:
                        with open(sf, "r", encoding="utf-8") as fh:
                            if fh.read().strip() == sig:
                                vecs = np.load(cf)
                                if vecs is not None and vecs.ndim != 2:
                                    vecs = None
                    except Exception:
                        vecs = None

                if vecs is None:
                    collected: List[np.ndarray] = []
                    # 旧策略：每个视频按自身时长自适应抽 4~6 帧，全部有效帧入库；
                    # 文件夹累计到 FOLDER_MAX_FRAMES 就停止处理剩余视频。
                    for v in videos:
                        if should_stop and should_stop():
                            break
                        if len(collected) >= FOLDER_MAX_FRAMES:
                            break
                        try:
                            got = face_mod.video_frame_embeddings(v)
                        except Exception:
                            continue
                        if got:
                            collected.extend(got)

                    # 建库时就把文件夹内所有帧聚合成 1 个代表向量：
                    # 去掉最差的一部分，再按排名倒数加权求和并归一化。
                    agg = aggregate_folder_vectors(
                        np.vstack(collected) if collected else None
                    )
                    vecs = (
                        agg.reshape(1, -1).astype(np.float32)
                        if agg is not None
                        else np.zeros((0, 512), dtype=np.float32)
                    )
                    try:
                        np.save(cf, vecs)
                        with open(sf, "w", encoding="utf-8") as fh:
                            fh.write(sig)
                    except OSError:
                        pass

                if len(vecs):
                    with lock:
                        owners.extend([folder] * len(vecs))
                        frames.append(vecs)
            except Exception:
                continue
            finally:
                with lock:
                    done += 1
                    if on_progress and (done % 5 == 0 or done == total):
                        on_progress(done, total)

    # 实测（16 核 + RTX 5060）：
    #   2 线程 0.69 s/视频，4 线程 0.26 s/视频（2.6x），8 线程 0.22 s/视频（仅再快 16%）
    # 取 4 线程作为默认值：收益最大的拐点，也不会过多抢占本就用于解码的 CPU。
    workers = max(1, min(4, (os.cpu_count() or 4)))
    chunks: List[List[Tuple[str, List[str]]]] = [[] for _ in range(workers)]
    for i, it in enumerate(items):
        chunks[i % workers].append(it)

    threads = [
        threading.Thread(target=work, args=(c,), daemon=True) for c in chunks if c
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if not frames:
        return [], np.zeros((0, 512), dtype=np.float32)
    return owners, np.vstack(frames)


# ---------------------------------------------------------------- 检索

# 低于该余弦相似度的结果视为「不是同一个人」，直接不展示。
# ArcFace 的分布：同一个人通常 > 0.5，不同的人多在 0.15~0.25。
DEFAULT_MIN_SIM = 0.6

# 文件夹得分 = 该文件夹相似度最高的 K 帧的平均值。
# 取 Top-K 而不是全部平均：文件夹里总有些没拍到正脸的帧会把平均拉低，
# 只保留最像的几帧能更稳定地反映「这个文件夹是不是这个人」。
DEFAULT_TOP_K = 3


def search(
    query_vec: np.ndarray,
    folders: Sequence[object],
    mat: np.ndarray,
    top_n: int,
    min_sim: float = DEFAULT_MIN_SIM,
    top_k: int = DEFAULT_TOP_K,
) -> List[Tuple[float, object]]:
    """按余弦相似度降序返回 [(相似度, 文件夹)]，每个文件夹只出现一次。

    文件夹得分 = 该文件夹内相似度最高的 top_k 帧的平均值（Top-K 平均）。
    - 忽略没拍到正脸/模糊的低分帧
    - 不直接用最高单帧，避免个别偶然高分主导结果
    向量均已归一化。
    """
    if mat.size == 0 or not folders:
        return []
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(q)
    if n <= 0:
        return []
    q = q / n
    sims = mat @ q

    # 按文件夹归组
    grouped: Dict[object, List[float]] = {}
    for folder, s in zip(folders, sims):
        grouped.setdefault(folder, []).append(float(s))

    k = max(1, int(top_k))
    ranked: List[Tuple[float, object]] = []
    for folder, vals in grouped.items():
        vals.sort(reverse=True)
        top = vals[:k]  # 相似度最高的 K 帧
        ranked.append((sum(top) / len(top), folder))

    ranked.sort(key=lambda kv: kv[0], reverse=True)
    # 阈值采用“达到或超过”语义，与归类任务的 ≥ 阈值保持一致。
    return [(s, f) for s, f in ranked if s >= min_sim][:top_n]
