# Ultralytics YOLO 🚀, AGPL-3.0 license

import contextlib
import glob
import os
import shutil
from datetime import datetime
from pathlib import Path

class WorkingDirectory(contextlib.ContextDecorator):

    def __init__(self, new_dir):

        self.dir = new_dir
        self.cwd = Path.cwd().resolve()

    def __enter__(self):

        os.chdir(self.dir)

    def __exit__(self, exc_type, exc_val, exc_tb):

        os.chdir(self.cwd)

def increment_path(path, exist_ok=False, sep='', mkdir=False):

    path = Path(path)
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(''), path.suffix) if path.is_file() else (path, '')

        for n in range(2, 9999):
            p = f'{path}{sep}{n}{suffix}'
            if not os.path.exists(p):
                break
        path = Path(p)

    if mkdir:
        path.mkdir(parents=True, exist_ok=True)

    return path

def file_age(path=__file__):

    dt = (datetime.now() - datetime.fromtimestamp(Path(path).stat().st_mtime))
    return dt.days

def file_date(path=__file__):

    t = datetime.fromtimestamp(Path(path).stat().st_mtime)
    return f'{t.year}-{t.month}-{t.day}'

def file_size(path):

    if isinstance(path, (str, Path)):
        mb = 1 << 20
        path = Path(path)
        if path.is_file():
            return path.stat().st_size / mb
        elif path.is_dir():
            return sum(f.stat().st_size for f in path.glob('**/*') if f.is_file()) / mb
    return 0.0

def get_latest_run(search_dir='.'):

    last_list = glob.glob(f'{search_dir}/**/last*.pt', recursive=True)
    return max(last_list, key=os.path.getctime) if last_list else ''

def make_dirs(dir='new_dir/'):

    dir = Path(dir)
    if dir.exists():
        shutil.rmtree(dir)
    for p in dir, dir / 'labels', dir / 'images':
        p.mkdir(parents=True, exist_ok=True)
    return dir
