#!/usr/bin/env python3
"""原子技能标注服务器 —— 零依赖(stdlib),视频帧精确标注。

用法: python3 server.py [--port 8899]
数据: 标注结果写入 ../atom_annotations.json (atom_skill/ 下)
"""
import json, os, re, sys, argparse, mimetypes
import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ANNOT_PATH = os.path.join(HERE, '..', 'atom_annotations.json')
LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf'
LOCAL_VIDEOS = os.path.join(HERE, 'videos')
FPS = 50

def build_clips():
    """扫描技能库,建立 clip 清单: 名称/视频路径/帧数/类别。"""
    meta = json.load(open(os.path.join(LIB, 'clips_meta.json')))
    clips = {}
    entries = meta.values() if isinstance(meta, dict) else meta
    for m in entries:
        name = m['name']
        vid = os.path.join(LIB, 'videos', f'{name}_ref.mp4')
        if os.path.exists(vid):
            clips[name] = {
                'name': name, 'video': vid, 'nframes': m['nframes'],
                'category': m.get('category', '?'), 'subtype': m.get('subtype', ''),
            }
    # 起身 clip(2x 加速版,视频已做帧复制对齐 50fps)
    import glob
    for npz_path in sorted(glob.glob('/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/getup_candidates_v1_2x/*.npz')):
        name = os.path.basename(npz_path)[:-4]
        vid = os.path.join(LOCAL_VIDEOS, f'{name}_ref.mp4')
        if not os.path.exists(vid):
            continue
        nf = int(_load_npz_validated(npz_path)['joint_pos'].shape[0])
        clips[name] = {
            'name': name, 'video': vid, 'nframes': nf,
            'category': 'getup', 'subtype': 'getup',
        }
    # 加速版 clip(2x): 覆盖同名库内条目 —— 标注以加速后数据为准
    for npz_path in sorted(glob.glob('/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/accelerated_v1_2x/*.npz')):
        name = os.path.basename(npz_path)[:-4]
        vid = os.path.join(LOCAL_VIDEOS, f'{name}_ref.mp4')
        if not os.path.exists(vid) or name not in clips:
            continue
        nf = int(_load_npz_validated(npz_path)['joint_pos'].shape[0])
        clips[name]['video'] = vid
        clips[name]['nframes'] = nf
        clips[name]['subtype'] += '+2x'
    return clips

CLIPS = build_clips()

def load_annotations():
    if os.path.exists(ANNOT_PATH):
        return json.load(open(ANNOT_PATH))
    return {'version': 1, 'fps': FPS, 'clips': {}}

def save_annotations(data):
    tmp = ANNOT_PATH + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, ANNOT_PATH)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 静默

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, range_ok=False):
        if not os.path.exists(path):
            self.send_error(404); return
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
        rng = self.headers.get('Range') if range_ok else None
        if rng:
            m = re.match(r'bytes=(\d*)-(\d*)', rng)
            start = int(m.group(1)) if m.group(1) else 0
            end = int(m.group(2)) if m.group(2) else size - 1
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with open(path, 'rb') as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk: break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        else:
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(size))
            if range_ok:
                self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with open(path, 'rb') as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk: break
                    self.wfile.write(chunk)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/' or path == '/index.html':
            self._file(os.path.join(HERE, 'index.html'))
        elif path == '/api/clips':
            self._json({
                'fps': FPS,
                'clips': [
                    {'name': c['name'], 'nframes': c['nframes'],
                     'category': c['category'], 'subtype': c['subtype']}
                    for c in sorted(CLIPS.values(), key=lambda x: (x['category'], x['name']))
                ],
            })
        elif path == '/api/annotations':
            self._json(load_annotations())
        elif path.startswith('/video/'):
            name = path[len('/video/'):]
            clip = CLIPS.get(name)
            if clip:
                self._file(clip['video'], range_ok=True)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.split('?')[0] == '/api/save':
            length = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(length))
            if data.get('version') != 1 or 'clips' not in data:
                self._json({'ok': False, 'error': 'bad format'}, 400); return
            save_annotations(data)
            self._json({'ok': True})
        else:
            self.send_error(404)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8899)
    args = ap.parse_args()
    print(f'clips loaded: {len(CLIPS)}')
    print(f'serving on http://0.0.0.0:{args.port}')
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()
