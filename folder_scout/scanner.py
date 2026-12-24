import os
import stat
import string
from typing import List, Optional, Callable


def list_drives() -> List[str]:
    return [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]


def _is_reparse(entry: os.DirEntry) -> bool:
    """junction / symlink 等重解析点，跳过防止目录循环。"""
    try:
        attrs = entry.stat(follow_symlinks=False).st_file_attributes
        return bool(attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return True


def scan_folders(
    root: str,
    on_progress: Optional[Callable[[int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    progress_every: int = 2000,
    on_error: Optional[Callable[[str, OSError], None]] = None,
    stop_at_first_file_folder: bool = True,
) -> List[str]:
    """扫描 root 下所有目录，只返回「直接包含文件」的目录。

    只要某目录下直接有文件，就收集该目录并停止向下递归——即只保留
    最后一层含文件的目录，不再返回它的上级，也不返回它的子目录。
    """
    paths: List[str] = []
    stack: List[str] = [root]
    count = 0
    while stack:
        if should_stop and should_stop():
            break
        cur = stack.pop()
        try:
            has_file = False
            subdirs: List[str] = []
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if _is_reparse(entry):
                                continue
                            subdirs.append(entry.path)
                        else:
                            has_file = True
                    except OSError:
                        continue
            count += 1
            if on_progress and count % progress_every == 0:
                on_progress(len(paths))
            if has_file:
                # 命中：收下本目录；旧关键词模式默认不再下探，数据库索引则继续递归。
                paths.append(cur)
                if stop_at_first_file_folder:
                    continue
            # 数据库索引需要递归：父目录有文件，不代表子目录里的文件就不用检索。
            if not has_file or not stop_at_first_file_folder:
                stack.extend(subdirs)
        except OSError as exc:
            if on_error:
                on_error(cur, exc)
            continue
    if on_progress:
        on_progress(len(paths))
    return paths
