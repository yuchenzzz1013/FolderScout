# -*- mode: python ; coding: utf-8 -*-

import os
from PyInstaller.utils.hooks import collect_all

onnx_datas, onnx_binaries, onnx_hidden = collect_all('onnxruntime')
cv_datas, cv_binaries, cv_hidden = collect_all('cv2')
# PyAV 自带 ffmpeg 动态库（libavcodec 等），用于快速抽帧
av_datas, av_binaries, av_hidden = collect_all('av')

# OpenCV 自带的 CUDA / 示例数据等用不到，剔除可省下大量体积
_CV_SKIP = ('cuda', 'aruco', 'barcode', 'ccm', 'gapi', 'java', 'js')
cv_datas = [d for d in cv_datas if not any(part in d[1].lower() for part in _CV_SKIP)]
cv_binaries = [b for b in cv_binaries if not any(part in b[1].lower() for part in _CV_SKIP)]

datas = onnx_datas + cv_datas + av_datas
binaries = onnx_binaries + cv_binaries + av_binaries
hiddenimports = (
    ['rapidfuzz', 'folder_scout']
    + onnx_hidden + cv_hidden + av_hidden
)

# ---- CUDA / cuDNN（GPU 推理）----
# 由 onnxruntime-gpu[cuda,cudnn] 提供的 nvidia-* 包，DLL 在 nvidia/<pkg>/bin 下。
# 打包时统一放到 _internal/nvidia/<pkg>/bin，运行时由 face.prepare_cuda_dll_paths()
# 通过 add_dll_directory 登记。缺少这些库时程序会自动回落到 CPU。
_nvidia_bin_dirs = []
try:
    import site as _site

    for _root in _site.getsitepackages():
        _nv = os.path.join(_root, 'nvidia')
        if os.path.isdir(_nv):
            for _sub in sorted(os.listdir(_nv)):
                _b = os.path.join(_nv, _sub, 'bin')
                if os.path.isdir(_b):
                    _nvidia_bin_dirs.append((_b, _sub))
except Exception:
    pass

for _src_bin, _sub in _nvidia_bin_dirs:
    for _fn in os.listdir(_src_bin):
        if _fn.lower().endswith('.dll'):
            binaries.append(
                (os.path.join(_src_bin, _fn), os.path.join('nvidia', _sub, 'bin'))
            )

# 只打包人脸模型；已经不再使用文本语义模型。
model_dir = os.path.join(os.getcwd(), 'models', 'face')
if os.path.isdir(model_dir):
    for dirpath, _dirnames, filenames in os.walk(model_dir):
        rel = os.path.relpath(dirpath, model_dir)
        dest = 'models/face' if rel == os.curdir else os.path.join('models/face', rel)
        for fn in filenames:
            if not fn.lower().endswith('.onnx'):
                continue
            datas.append((os.path.join(dirpath, fn), dest))

a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter', 'matplotlib', 'scipy', 'pandas', 'fastembed',
        # PySide6 为满足依赖被拉入的无关模块，本程序只用 QtWidgets/QtCore
        'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets',
        'PySide6.QtWebEngineQuick', 'PySide6.QtWebChannel',
        'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets',
        'PySide6.QtMultimedia', 'PySide6.QtMultimediaWidgets',
        'PySide6.QtPdf', 'PySide6.QtPdfWidgets', 'PySide6.QtSql',
        'PySide6.QtTest', 'PySide6.QtBluetooth', 'PySide6.QtDesigner',
        'PySide6.QtOpenGL', 'PySide6.QtOpenGLWidgets',
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='FolderScout',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='FolderScout',
)
