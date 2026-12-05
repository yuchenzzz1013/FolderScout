"""人脸检测 / 特征提取（SCRFD + ArcFace，ONNX Runtime 推理）。

- det_10g.onnx        : SCRFD 人脸检测，输出 bbox + 5 个关键点
- w600k_r50.onnx      : ArcFace 特征提取，112x112 输入，输出 512 维特征

对外只需要 image_to_embedding(path)，返回 512 维单位向量，无法识别时返回 None。
"""

import os
import sys
import threading
from typing import List, Optional, Tuple

import numpy as np

MODEL_DIR_NAME = "face"
DET_NAME = "det_10g.onnx"
REC_NAME = "w600k_r50.onnx"

# 检测输入边长（SCRFD 常用 640），与训练时的尺度大致对齐即可
# 检测输入边长：实测 det_10g 在 320 下对特写照片效果最好（分数量级明显更高），
# 640 反而会把大脸压得检测不出来，因此只用 320。
DET_SIZES = (320,)
DET_THRESH = 0.5
NMS_THRESH = 0.4

# 三个 stride 对应的特征图尺度
_STRIDES = (8, 16, 32)
_ANCHOR_NUM = 2

# ArcFace 标准 5 点模板（112x112）
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

_model_lock = threading.Lock()
_det_sess = None
_rec_sess = None
_load_error: Optional[str] = None


def _resource_dir() -> str:
    """PyInstaller 打包后为 _MEIPASS；源码运行时为项目根目录。"""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def model_dir() -> str:
    return os.path.join(_resource_dir(), "models", MODEL_DIR_NAME)


def is_available() -> bool:
    d = model_dir()
    return os.path.isfile(os.path.join(d, DET_NAME)) and os.path.isfile(
        os.path.join(d, REC_NAME)
    )


def get_load_error() -> Optional[str]:
    return _load_error


def is_ready() -> bool:
    return _det_sess is not None and _rec_sess is not None


# 是否成功用上了 GPU（供界面显示）
_active_providers: List[str] = []
_cuda_ready = False
# 保存 add_dll_directory 返回的句柄，否则会被回收导致目录失效
_dll_handles: List = []
_dll_paths_ready = False


def active_providers() -> List[str]:
    return list(_active_providers)


def is_cuda_active() -> bool:
    return _cuda_ready


def _cuda_bin_dirs() -> List[str]:
    """找出 nvidia-* 包里的 DLL 目录。"""
    if os.name != "nt":
        return []
    roots: List[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    try:
        import site

        try:
            roots.extend(site.getsitepackages())
        except Exception:
            pass
        try:
            roots.append(site.getusersitepackages())
        except Exception:
            pass
    except Exception:
        pass
    # 也覆盖当前文件所在环境的 site-packages
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sp = os.path.join(os.path.dirname(here), "Lib", "site-packages")
    if os.path.isdir(sp):
        roots.append(sp)
    roots.append(os.path.dirname(here))

    dirs: List[str] = []
    seen = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        nv = os.path.join(root, "nvidia")
        if not os.path.isdir(nv):
            continue
        for sub in sorted(os.listdir(nv)):
            binpath = os.path.join(nv, sub, "bin")
            if os.path.isdir(binpath) and binpath not in seen:
                seen.add(binpath)
                dirs.append(binpath)
    return dirs


def prepare_cuda_dll_paths() -> bool:
    """把 nvidia-* 包里的 DLL 目录登记到进程搜索路径。

    - 必须在加载 onnxruntime / 创建 CUDA 会话之前调用
    - 必须在主线程调用一次（add_dll_directory 与调用线程绑定），
      因此这里做成幂等，可在导入模块时先行执行。
    """
    global _cuda_ready, _dll_paths_ready
    if _dll_paths_ready:
        return _cuda_ready
    if os.name != "nt":
        _dll_paths_ready = True
        return False
    dirs = _cuda_bin_dirs()
    if not dirs:
        _dll_paths_ready = True
        return False
    for dpath in dirs:
        try:
            _dll_handles.append(os.add_dll_directory(dpath))
        except (AttributeError, OSError):
            pass
        # PATH 方式作为兜底（部分依赖仍走传统搜索）
        cur = os.environ.get("PATH", "")
        if dpath not in cur:
            os.environ["PATH"] = dpath + os.pathsep + cur
    _dll_paths_ready = True
    _cuda_ready = True
    return True


# 模块导入时就在主线程把路径准备好，避免在工作线程里做无效操作
prepare_cuda_dll_paths()


def _build_providers(ort) -> List:
    """优先 GPU，不可用时回落到 CPU。"""
    available = []
    try:
        available = ort.get_available_providers()
    except Exception:
        available = ["CPUExecutionProvider"]

    if "CUDAExecutionProvider" in available:
        prepare_cuda_dll_paths()
        # 把 CUDA 放前面，CPU 作为兜底
        return [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def _load():
    global _det_sess, _rec_sess, _load_error, _active_providers, _cuda_ready
    if _det_sess is not None and _rec_sess is not None:
        return
    with _model_lock:
        if _det_sess is not None and _rec_sess is not None:
            return
        try:
            import onnxruntime as ort

            d = model_dir()
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            det = os.path.join(d, DET_NAME)
            rec = os.path.join(d, REC_NAME)
            if not os.path.isfile(det) or not os.path.isfile(rec):
                raise FileNotFoundError(f"人脸模型缺失：{det} / {rec}")

            providers = _build_providers(ort)
            try:
                _det_sess = ort.InferenceSession(det, sess_options=so, providers=providers)
                _rec_sess = ort.InferenceSession(rec, sess_options=so, providers=providers)
                # 真正跑一次，确认 GPU 没有在运行时失败（cudnn 缺失只在首次推理暴露）
                used = _det_sess.get_providers()
                if "CUDAExecutionProvider" in used:
                    probe = np.zeros((1, 3, 320, 320), dtype=np.float32) + 128.0
                    _det_sess.run(
                        None, {_det_sess.get_inputs()[0].name: probe}
                    )
                _active_providers = list(used)
            except Exception:
                # GPU 失败：清空后重来，退到纯 CPU
                _det_sess = ort.InferenceSession(
                    det, sess_options=so, providers=["CPUExecutionProvider"]
                )
                _rec_sess = ort.InferenceSession(
                    rec, sess_options=so, providers=["CPUExecutionProvider"]
                )
                _active_providers = list(_det_sess.get_providers())
                _cuda_ready = False
            _load_error = None
        except Exception as e:  # noqa: BLE001
            _load_error = str(e)
            _det_sess = None
            _rec_sess = None


def warmup():
    """后台预热，失败不抛出。"""
    _load()


# ---------------------------------------------------------------- 检测


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, distance.shape[1], 2):
        out.append(points[:, 0] + distance[:, i])
        out.append(points[:, 1] + distance[:, i + 1])
    return np.stack(out, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1, y1, x2, y2, scores = (
        dets[:, 0],
        dets[:, 1],
        dets[:, 2],
        dets[:, 3],
        dets[:, 4],
    )
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ovr <= thresh]
    return keep


def detect(
    img_bgr: np.ndarray, thresh: Optional[float] = None
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """返回 [(bbox(4,), kps(5,2), score)]，按 score 降序。

    尝试多个输入尺度并合并结果：特写照片（脸占满画面）在 640 下置信度偏低，
    缩小到 320 反而更稳，因此多尺度取并集后统一做 NMS。
    """
    _load()
    if _det_sess is None:
        raise RuntimeError(_load_error or "人脸检测模型未加载")

    t = DET_THRESH if thresh is None else thresh

    all_scores, all_boxes, all_kps = [], [], []
    for size in DET_SIZES:
        s, b, k = _detect_at(img_bgr, size, t)
        if s.size:
            all_scores.append(s)
            all_boxes.append(b)
            all_kps.append(k)

    if not all_scores:
        return []

    scores = np.concatenate(all_scores)
    boxes = np.concatenate(all_boxes)
    kps = np.concatenate(all_kps)

    dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)
    keep = _nms(dets, NMS_THRESH)
    dets = dets[keep]
    kps = kps[keep]

    out = [
        (dets[i, :4], kps[i].reshape(5, 2), float(dets[i, 4]))
        for i in range(dets.shape[0])
    ]
    out.sort(key=lambda x: x[2], reverse=True)
    return out


def _detect_at(img_bgr: np.ndarray, size: int, thresh: float):
    """在指定输入边长下跑一次检测，坐标已还原到原图。"""
    h0, w0 = img_bgr.shape[:2]
    # det_10g 的输出分支尺寸随输入变化，必须等比缩放后补边成正方形
    scale = min(size / h0, size / w0)
    nh, nw = max(1, int(round(h0 * scale))), max(1, int(round(w0 * scale)))
    resized = cv_resize(img_bgr, nw, nh)

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[:nh, :nw] = resized.astype(np.float32)

    # det_10g 需要标准 ArcFace 归一化：(x - 127.5) / 128
    blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]

    inp = _det_sess.get_inputs()[0].name
    outs = _det_sess.run(None, {inp: blob})

    n_stride = len(_STRIDES)
    scores_list, bboxes_list, kpss_list = [], [], []
    for idx, stride in enumerate(_STRIDES):
        scores = outs[idx].reshape(-1)
        bbox_preds = outs[idx + n_stride].reshape(-1, 4) * stride
        kps_preds = outs[idx + 2 * n_stride].reshape(-1, 10) * stride

        # 以模型实际 anchor 数为准反推特征图边长，避免硬编码尺寸导致错位
        num = scores.shape[0]
        fh = fw = int(round((num // _ANCHOR_NUM) ** 0.5))
        if fh * fw * _ANCHOR_NUM != num:
            raise RuntimeError(f"检测输出尺寸异常：stride={stride} anchors={num}")

        anchor_centers = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1)
        anchor_centers = (anchor_centers * stride).astype(np.float32)
        anchor_centers = np.repeat(anchor_centers.reshape(-1, 2), _ANCHOR_NUM, axis=0)

        pos = np.where(scores >= thresh)[0]
        if pos.size == 0:
            continue
        scores_list.append(scores[pos])
        bboxes_list.append(_distance2bbox(anchor_centers[pos], bbox_preds[pos]))
        kpss_list.append(_distance2kps(anchor_centers[pos], kps_preds[pos]))

    if not scores_list:
        return np.zeros(0), np.zeros((0, 4)), np.zeros((0, 5, 2))

    scores = np.concatenate(scores_list)
    boxes = np.concatenate(bboxes_list)
    kps = np.concatenate(kpss_list)

    # 从画布坐标还原回原图坐标
    if scale != 1.0:
        boxes = boxes / scale
        kps = kps / scale

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w0 - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h0 - 1)
    return scores, boxes, kps


# ---------------------------------------------------------------- 对齐 + 特征


def _umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """估计相似变换（含旋转、缩放、平移），返回 2x3 矩阵。"""
    num = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    a = dst_demean.T @ src_demean / num
    d = np.ones((2,), dtype=np.float32)
    if np.linalg.det(a) < 0:
        d[1] = -1.0
    t = np.diag(d)
    u, s, vt = np.linalg.svd(a)
    rank = np.linalg.matrix_rank(a)
    if rank == 0:
        raise np.linalg.LinAlgError("退化的人脸关键点")
    if rank == 1:
        d[1] = -1.0
        t = np.diag(d)
        u, s, vt = np.linalg.svd(a @ t)
        if np.linalg.det(u) * np.linalg.det(vt) < 0:
            u[:, -1] *= -1
    r = u @ t @ vt
    # 标准 Umeyama 缩放系数：奇异值之和 / 源点方差
    var_src = (src_demean ** 2).sum() / num
    if var_src <= 0:
        raise np.linalg.LinAlgError("退化的人脸关键点")
    scale = float((s * d).sum() / var_src)

    t_vec = dst_mean - scale * (r @ src_mean)
    m = np.hstack([scale * r, t_vec[:, None]]).astype(np.float32)
    return m


def _warp(img: np.ndarray, m: np.ndarray, out_size: int) -> np.ndarray:
    """按仿射矩阵 m 对图像做双线性采样，输出 out_size x out_size。

    优先用 cv2.warpAffine（C++ 优化，比逐点 numpy 采样快一个数量级）。
    """
    try:
        import cv2

        # warpAffine 的约定与我们的 m 一致：dst(x,y) = src(M11*x + M12*y + M13, ...)
        return cv2.warpAffine(
            img,
            m.astype(np.float32),
            (out_size, out_size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        pass
    # 兜底：numpy 逐点采样
    xs, ys = np.meshgrid(np.arange(out_size), np.arange(out_size))
    ones = np.ones_like(xs)
    coords = np.stack([xs, ys, ones], axis=0).reshape(3, -1).astype(np.float32)
    src = m @ coords
    sx = src[0].reshape(out_size, out_size)
    sy = src[1].reshape(out_size, out_size)
    return _bilinear(img, sx, sy)


def _bilinear(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    sx = np.clip(sx, 0, w - 1)
    sy = np.clip(sy, 0, h - 1)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]
    p00 = img[y0, x0].astype(np.float32)
    p01 = img[y0, x1].astype(np.float32)
    p10 = img[y1, x0].astype(np.float32)
    p11 = img[y1, x1].astype(np.float32)
    top = p00 * (1 - wx) + p01 * wx
    bot = p10 * (1 - wx) + p11 * wx
    return top * (1 - wy) + bot * wy


def cv_resize(img: np.ndarray, nw: int, nh: int) -> np.ndarray:
    """双线性缩放。优先用 OpenCV 的 C++ 实现（比纯 numpy 快约 20 倍）。"""
    h, w = img.shape[:2]
    if h == nh and w == nw:
        return img
    try:
        import cv2

        # cv2.resize 不支持 float32 的 3 通道以外的特殊布局，但这里就是 HxWx3
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    except Exception:
        pass
    # 兜底：纯 numpy 实现（没有 cv2 时）
    sx = (np.arange(nw) + 0.5) * (w / nw) - 0.5
    sy = (np.arange(nh) + 0.5) * (h / nh) - 0.5
    grid_x, grid_y = np.meshgrid(sx, sy)
    return _bilinear(img, grid_x.astype(np.float32), grid_y.astype(np.float32))


def align_face(img: np.ndarray, kps: np.ndarray, out_size: int = 112) -> np.ndarray:
    # _warp 里是用目标像素坐标去反查源图坐标，因此矩阵必须是「标准模板 -> 原图关键点」
    # 这个方向。反过来算会让采样点落到图像外，得到一整块纯色，特征全变成噪声。
    m = _umeyama(_ARCFACE_DST, kps.astype(np.float32))
    return _warp(img.astype(np.float32), m, out_size)


def extract(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """对已定位的人脸提取 512 维单位向量。"""
    _load()
    if _rec_sess is None:
        raise RuntimeError(_load_error or "人脸特征模型未加载")
    face = align_face(img_bgr, kps, 112)
    blob = (face - 127.5) / 127.5
    blob = blob.transpose(2, 0, 1)[None, ...].astype(np.float32)
    inp = _rec_sess.get_inputs()[0].name
    out = _rec_sess.run(None, {inp: blob})[0].reshape(-1)
    norm = np.linalg.norm(out)
    if norm <= 0:
        return out
    return out / norm


def extract_batch(items: List[Tuple[np.ndarray, np.ndarray]]) -> List[np.ndarray]:
    """批量提取特征：[(图像, 关键点), ...] -> 512 维单位向量列表。

    特征模型支持动态 batch，一次送多张比逐张快得多
    （实测 batch=16 时约 1.4 ms/帧，而逐帧约 6.6 ms/帧）。
    """
    if not items:
        return []
    _load()
    if _rec_sess is None:
        raise RuntimeError(_load_error or "人脸特征模型未加载")

    aligned = []
    for img_bgr, kps in items:
        try:
            aligned.append(align_face(img_bgr, kps, 112))
        except Exception:
            aligned.append(None)
    valid_idx = [i for i, a in enumerate(aligned) if a is not None]
    out_vecs: List[Optional[np.ndarray]] = [None] * len(items)
    if not valid_idx:
        return [np.zeros(512, dtype=np.float32) for _ in items]

    inp = _rec_sess.get_inputs()[0].name
    BATCH = 16
    for start in range(0, len(valid_idx), BATCH):
        chunk = valid_idx[start:start + BATCH]
        try:
            arr = np.stack([aligned[i] for i in chunk], axis=0)  # N,H,W,C
            blob = (arr - 127.5) / 127.5
            blob = blob.transpose(0, 3, 1, 2).astype(np.float32)
            outs = _rec_sess.run(None, {inp: blob})[0]
            outs = np.asarray(outs, dtype=np.float32).reshape(len(chunk), -1)
            norms = np.linalg.norm(outs, axis=1, keepdims=True)
            norms[norms <= 0] = 1.0
            outs = outs / norms
            for k, i in enumerate(chunk):
                out_vecs[i] = outs[k]
        except Exception:
            # 批处理失败时退化为逐张
            for i in chunk:
                try:
                    out_vecs[i] = extract(items[i][0], items[i][1])
                except Exception:
                    out_vecs[i] = np.zeros(512, dtype=np.float32)

    return [v if v is not None else np.zeros(512, dtype=np.float32) for v in out_vecs]


# ---------------------------------------------------------------- 对外接口


def read_image(path: str) -> np.ndarray:
    """读图并转成 BGR float32。"""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
    # RGB -> BGR
    return arr[:, :, ::-1]


def image_to_embedding(path: str) -> Optional[np.ndarray]:
    """图片 -> 512 维特征；检测不到人脸返回 None。"""
    if not is_available():
        return None
    img = read_image(path)
    faces = detect(img)
    if not faces:
        return None
    best = pick_main_face(faces, img.shape[1], img.shape[0])
    if best is None:
        return None
    return extract(img, best[1])


def pick_main_face(
    faces: List[Tuple[np.ndarray, np.ndarray, float]], w: int, h: int
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """从检测结果里挑出「主体人脸」。

    不能只按分数或只按面积挑：SCRFD 在图片边缘容易出现高分的伪影框
    （例如 bbox=(368,0,383,20) 这种贴边小框），按分数挑会选中它；
    而误检里也常有大框，按面积挑同样会选错。

    这里用综合得分：置信度 × 面积占比 × 居中程度，并要求框不能贴边、
    宽高比接近人脸（约 0.6~1.1）、最小尺寸够大。
    """
    best, best_score = None, 0.0
    img_area = float(max(1, w * h))
    for bbox, kps, score in faces:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = x2 - x1, y2 - y1
        if bw < 24 or bh < 24:
            continue  # 太小的框基本是噪声
        # 贴边：框几乎紧贴图像边缘时丢弃
        margin = 2.0
        if x1 <= margin or y1 <= margin or x2 >= w - margin or y2 >= h - margin:
            continue
        ratio = bw / bh if bh > 0 else 0.0
        if not (0.55 <= ratio <= 1.15):
            continue

        area_frac = (bw * bh) / img_area
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        # 归一化到 [-1, 1]，越靠中心越小
        dx = (cx - w / 2.0) / (w / 2.0)
        dy = (cy - h / 2.0) / (h / 2.0)
        center_pen = float(np.hypot(dx, dy))  # 0 = 正中，~1.41 = 角落

        combined = score * (0.35 + area_frac) * max(0.1, 1.0 - 0.5 * center_pen)
        if combined > best_score:
            best_score = combined
            best = (bbox, kps, score)

    if best is not None:
        return best

    # 全部被过滤掉（例如人脸确实贴着边）时，退化到面积最大的一个
    def _area(f):
        b = f[0]
        return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))

    return max(faces, key=_area)




# ---------------------------------------------------------------- 视频

# 只在该视频的前 N 秒内抽帧（None = 不限制，处理全片）。
#
# 实测：把 N 设成 60 相比全片只省约 14% 时间（seek 成本与目标位置无关），
# 但会遇到「前 60 秒没有人脸」的视频从而整片漏检，因此默认关闭（None）。
# 如果你的视频人脸都在开头，可以改成 60~120 换取少量提速。
VIDEO_MAX_SECONDS = None

# 一段视频里抽取多少帧来检测。
# 单次 seek 有固定成本（几十毫秒），帧数直接决定耗时。
# 取 6：配合「文件夹级早停」，实测整体快 3.7 倍，且检索结果不变
# （文件夹里通常有多个视频，少量帧就足够覆盖到人脸）。
VIDEO_MAX_FRAMES = 6

# 按「有效时长」（已按 VIDEO_MAX_SECONDS 截断）自适应抽帧：
# (时长上限秒, 抽帧数)，从上往下匹配第一条
VIDEO_FRAME_PLAN = (
    (10, 4),        # 10 秒内：4 帧
    (60, 6),        # 1 分钟内：6 帧
    (600, 6),       # 10 分钟内：6 帧
)
VIDEO_FRAME_PLAN_LONG = 6


def frames_for_duration(seconds: float) -> int:
    if not seconds or seconds <= 0:
        return VIDEO_MAX_FRAMES
    for limit, n in VIDEO_FRAME_PLAN:
        if seconds <= limit:
            return n
    return VIDEO_FRAME_PLAN_LONG


def effective_duration(seconds: float) -> float:
    """按 VIDEO_MAX_SECONDS 截断后的有效时长。"""
    if not seconds or seconds <= 0:
        return 0.0
    if VIDEO_MAX_SECONDS and VIDEO_MAX_SECONDS > 0:
        return min(seconds, float(VIDEO_MAX_SECONDS))
    return seconds


VIDEO_EXT = ".mp4"


def is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == VIDEO_EXT


def video_frame_embeddings(
    path: str, max_frames: Optional[int] = None
) -> List[np.ndarray]:
    """从 MP4 中均匀抽帧，返回所有检出人脸的帧的特征向量。

    - 用 PyAV 按时间点 seek（相对 OpenCV 的 per-frame seek 快约 4 倍），
      只解出目标位置的那一帧，不做全片解码
    - max_frames 为 None 时按视频时长自动决定抽帧数（越长越少）
    - 没检测到人脸的帧直接丢弃
    - 每帧取主体人脸提取 512 维特征
    """
    _load()
    frames = _grab_frames(path, max_frames)
    # 先逐帧做检测拿到关键点，再一次性批量提特征（批处理比逐张快约 4 倍）
    pending = []
    for img in frames:
        faces = detect(img)
        if not faces:
            continue
        best = pick_main_face(faces, img.shape[1], img.shape[0])
        if best is None:
            continue
        pending.append((img, best[1]))
    if not pending:
        return []
    return extract_batch(pending)


def _probe_duration(path: str) -> float:
    """读取视频时长（秒），失败返回 0。"""
    try:
        import av

        c = av.open(path)
        try:
            st = c.streams.video[0]
            if st.duration and st.time_base:
                return float(st.duration * st.time_base)
            if c.duration:
                return float(c.duration / av.time_base)
        finally:
            c.close()
    except Exception:
        pass
    try:
        import cv2

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if fps > 0 and n > 0:
            return float(n / fps)
    except Exception:
        pass
    return 0.0


def _grab_frames(path: str, max_frames: Optional[int]) -> List[np.ndarray]:
    """按时间点均匀抽样，返回 BGR float32 帧列表。优先 PyAV，失败回落到 OpenCV。"""
    full_dur = _probe_duration(path)
    # 只看前 VIDEO_MAX_SECONDS 秒
    dur = effective_duration(full_dur)
    if max_frames is None:
        max_frames = frames_for_duration(dur)
    try:
        return _grab_frames_pyav(path, max_frames, dur)
    except Exception:
        return _grab_frames_cv(path, max_frames, dur)


def _grab_frames_pyav(
    path: str, max_frames: int, limit_sec: Optional[float] = None
) -> List[np.ndarray]:
    import av

    out: List[np.ndarray] = []
    container = av.open(path)
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        # 视频总时长（秒）
        dur = None
        if stream.duration and stream.time_base:
            dur = float(stream.duration * stream.time_base)
        elif container.duration:
            dur = container.duration / float(av.time_base)

        # 只在 [0, limit_sec] 内取样
        if limit_sec and limit_sec > 0 and dur:
            dur = min(dur, float(limit_sec))
        elif limit_sec and limit_sec > 0 and not dur:
            dur = float(limit_sec)

        if dur and dur > 0:
            for i in range(max_frames):
                t = dur * i / max_frames
                try:
                    # backward=True：跳到 t 之前最近的关键帧，再解到目标位置
                    container.seek(int(t * av.time_base), backward=True, any_frame=False)
                except Exception:
                    continue
                try:
                    for frame in container.decode(stream):
                        arr = frame.to_ndarray(format="bgr24")
                        out.append(np.ascontiguousarray(arr, dtype=np.float32))
                        break
                except Exception:
                    continue
        else:
            # 拿不到时长时顺序读前若干帧
            n = 0
            for frame in container.decode(stream):
                arr = frame.to_ndarray(format="bgr24")
                out.append(np.ascontiguousarray(arr, dtype=np.float32))
                n += 1
                if n >= max_frames:
                    break
        return out
    finally:
        container.close()


def _grab_frames_cv(
    path: str, max_frames: int, limit_sec: Optional[float] = None
) -> List[np.ndarray]:
    """OpenCV 兜底实现（PyAV 不可用时）。"""
    import cv2

    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{path}")
    out: List[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        if total > 0:
            # 限定只在前 limit_sec 秒内取
            if limit_sec and limit_sec > 0 and fps > 0:
                cap_frames = min(total, int(limit_sec * fps))
            else:
                cap_frames = total
            cap_frames = max(1, cap_frames)
            for i in range(max_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap_frames * i / max_frames))
                ok, fr = cap.read()
                if ok and fr is not None:
                    out.append(np.ascontiguousarray(fr, dtype=np.float32))
        else:
            n = 0
            while n < max_frames:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                out.append(np.ascontiguousarray(fr, dtype=np.float32))
                n += 1
    finally:
        cap.release()
    return out


def aggregate_embeddings(vecs: List[np.ndarray]) -> Optional[np.ndarray]:
    """把多帧特征合成一个代表向量。

    直接平均会被拍摄角度差的帧污染，因此先算平均，再把离平均最远的帧剔除后重算，
    最后归一化。只有一帧时直接返回。
    """
    if not vecs:
        return None
    if len(vecs) == 1:
        v = vecs[0].astype(np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else None

    mat = np.vstack([v.astype(np.float32) for v in vecs])
    # 先归一化，避免个别幅值大的向量主导平均
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    mat = mat / norms

    mean = mat.mean(axis=0)
    if len(vecs) > 3:
        sims = mat @ (mean / (np.linalg.norm(mean) + 1e-9))
        # 丢掉最不像的 20%，减少姿态/模糊帧的影响
        keep_n = max(1, int(round(len(sims) * 0.8)))
        keep = np.argsort(-sims)[:keep_n]
        mean = mat[keep].mean(axis=0)

    n = np.linalg.norm(mean)
    return mean / n if n > 0 else None


def media_to_embedding(path: str) -> Optional[np.ndarray]:
    """图片或视频 -> 单个代表特征。检测不到人脸返回 None。"""
    if is_video(path):
        return aggregate_embeddings(video_frame_embeddings(path))
    return image_to_embedding(path)
