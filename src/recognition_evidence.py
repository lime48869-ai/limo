#!/usr/bin/env python3
"""Bounded asynchronous evidence archive; metadata written last marks completion."""
import copy
import html
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import queue
import threading
import time
import uuid
from urllib.parse import quote


def atomic_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(str(tmp),str(path))


def encode_image(frame, detections):
    import cv2
    image=frame.copy()
    for i,d in enumerate(detections):
        box=d.get('bbox',[])
        if len(box)==4:
            x,y,x2,y2=map(int,box)
            cv2.rectangle(image,(x,y),(x2,y2),(0,255,255),2)
            cv2.putText(image,'#%d %s %.2f'%(i,d.get('label',''),float(d.get('confidence',0))),
                        (max(0,x),max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
    ok,data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok:raise IOError('JPEG encoding failed')
    return data.tobytes()


class EvidenceArchive:
    def __init__(self, root, max_bytes=256*1024*1024, encoder=encode_image, warn=None):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.max_bytes=max_bytes;self.encoder=encoder;self.warn=warn or (lambda msg:None)
        self.used=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        self.full=False;self.jobs=queue.Queue(maxsize=4)
        self.thread=threading.Thread(target=self._worker,daemon=True);self.thread.start()

    def submit(self, frame, packet):
        if not packet.get('detections') or self.full:return None
        # Use UUID for filesystem names; never interpolate incoming label/path.
        key=uuid.uuid4().hex
        ref={'image':str(self.root/(key+'.jpg')),'metadata':str(self.root/(key+'.json')),
             'publisher_session':packet['publisher_session'],'frame_id':packet['frame_id'],
             'model_generation':packet['model_generation'],'capture_stamp':packet['capture_stamp']}
        try:self.jobs.put_nowait((frame.copy(),copy.deepcopy(packet),ref))
        except queue.Full:
            self.warn('evidence queue full; frame omitted');return None
        return ref

    def _worker(self):
        while True:
            frame,packet,ref=self.jobs.get()
            try:
                if self.full:continue
                jpeg=self.encoder(frame,packet['detections'])
                record=dict(packet,evidence=ref,status='ready')
                size=len(jpeg)+len(json.dumps(record,ensure_ascii=False).encode('utf-8'))+4096
                if self.used+size>self.max_bytes:
                    self.full=True;self.warn('evidence storage limit reached; existing evidence retained');continue
                path=Path(ref['image']);tmp=path.with_suffix('.tmp')
                tmp.write_bytes(jpeg);os.replace(str(tmp),str(path))
                atomic_json(ref['metadata'],record)
                self.used+=size
            except Exception as exc:self.warn('evidence write failed: '+str(exc))
            finally:self.jobs.task_done()


def _archive_path(root, raw):
    """Map old robot paths and portable paths into the current evidence tree."""
    if not isinstance(raw, str) or not raw.strip() or '\x00' in raw:
        raise ValueError('路径为空或类型错误')
    path = PurePosixPath(raw.replace('\\', '/'))
    if '..' in path.parts:
        raise ValueError('引用越出证据目录')
    if path.is_absolute() or PureWindowsPath(raw).is_absolute():
        # Old producers stored absolute paths. Prefer an exact local subtree,
        # then its named archive subtree; the original UUID archive was flat.
        try:
            relative = Path(raw).relative_to(root)
        except ValueError:
            markers = [i for i, part in enumerate(path.parts)
                       if part in (root.name, 'recognition_evidence')]
            relative = Path(*path.parts[markers[-1]+1:]) if markers else Path(path.name)
    else:
        if PureWindowsPath(raw).drive:
            raise ValueError('缺失盘符根目录')
        relative = Path(*path.parts)
    candidate = (root / relative).resolve()
    candidate.relative_to(root)
    return candidate


def _inspect_reference(root, folder, ref):
    if not isinstance(ref, dict):
        return {'status': 'invalid', 'reason': '图片引用格式错误'}
    try:
        image = _archive_path(root, ref.get('image'))
        meta = _archive_path(root, ref.get('metadata'))
        if image.suffix.lower() not in ('.jpg', '.jpeg', '.png') or meta.suffix.lower() != '.json':
            raise ValueError('图片或元数据的文件扩展名不符')
    except (ValueError, OSError, RuntimeError) as exc:
        return {'status': 'invalid', 'reason': '图片引用无效：' + str(exc)}
    try:
        missing = [label for label, path in (('图片', image), ('元数据', meta))
                   if not path.is_file() or path.stat().st_size == 0]
        if missing:
            return {'status': 'missing', 'reason': '缺失或空文件：' + '、'.join(missing)}
        if image.with_suffix('.json') != meta:
            raise ValueError('图片和元数据不属于同一存档文件对')
        with meta.open('rb') as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError('元数据超过单次核验的 64 KiB 上限')
        packet = json.loads(raw.decode('utf-8'))
        if not isinstance(packet, dict) or packet.get('status') != 'ready':
            raise ValueError('缺少写入完成标记')
        for key in ('publisher_session', 'model_generation', 'frame_id', 'capture_stamp'):
            if key in ref and (ref[key] is None or ref[key] != packet.get(key)):
                raise ValueError('元数据与地图标识不一致：' + key)
        if 'detection_index' in ref:
            index = ref['detection_index']
            detections = packet.get('detections')
            if type(index) is not int or not isinstance(detections, list) or not 0 <= index < len(detections):
                raise ValueError('检测框索引无法对应')
            detection = detections[index]
            if not isinstance(detection, dict) or any(
                    key in ref and ref[key] != detection.get(key) for key in ('label', 'bbox')):
                raise ValueError('检测框或类别与地图引用不一致')
    except (OSError, ValueError, RecursionError) as exc:
        return {'status': 'unverified', 'reason': '证据未核实：' + str(exc)}
    return {'status': 'available', 'detection_index': ref.get('detection_index'),
            'image': Path(os.path.relpath(str(image), str(folder))).as_posix(),
            'metadata': Path(os.path.relpath(str(meta), str(folder))).as_posix()}


def record_selection(root, query, found, stage='selected', run_id=None, task_id=None):
    x, y, label, entry = found
    entry = entry or {}
    root = Path(root).resolve()
    folder = root / 'navigation'
    folder.mkdir(parents=True, exist_ok=True)
    name = '%d_%s' % (int(time.time() * 1000000), uuid.uuid4().hex)
    evidence = entry.get('evidence', [])
    if not isinstance(evidence, list):
        evidence = [None]
    # The mapper keeps at most five references per instance. Handle larger
    # imported entries without issuing unbounded filesystem reads.
    files = [_inspect_reference(root, folder, ref) for ref in evidence[:5]]
    if len(evidence) > 5:
        files.append({'status': 'unverified', 'reason': '其余 %d 个历史引用未核实' % (len(evidence) - 5)})
    record = {'run_id': run_id, 'task_id': task_id, 'query': query, 'stage': stage,
              'label': label, 'map_position': {'x': x, 'y': y}, 'evidence_files': files,
              'instance_uid': entry.get('instance_uid'), 'entry': entry,
              'identity_note': 'Spatial semantic instance; category detection does not prove physical identity.'}
    atomic_json(folder / (name + '.json'), record)
    lines = ['<meta charset="utf-8"><title>导航目标证据</title>',
             '<h1>' + html.escape(query) + '</h1><pre>' +
             html.escape(json.dumps(record, ensure_ascii=False, indent=2)) + '</pre>']
    if not files:
        lines.append('<p>该实例没有历史图片证据；旧图片无法补造。</p>')
    for item in files:
        if item['status'] != 'available':
            lines.append('<p>' + html.escape(item['reason']) + '</p>')
            continue
        lines.append('<p>检测框 #%s · <a href="%s">原始元数据</a></p>' % (
            html.escape(str(item['detection_index'])), quote(item['metadata'])))
        lines.append('<img style="max-width:100%%" src="%s">' % quote(item['image']))
    page = folder / (name + '.html')
    tmp = page.with_suffix('.html.tmp')
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    os.replace(str(tmp), str(page))
    return str(page)


_selection_jobs = queue.Queue(maxsize=4)
_selection_lock = threading.Lock()
_selection_thread = None


def _write_selections():
    while True:
        job = _selection_jobs.get()
        try:
            job()
        finally:
            _selection_jobs.task_done()


def submit_selection(job):
    """Only navigation selection events enter this queue; never wait for disk I/O."""
    global _selection_thread
    with _selection_lock:
        if _selection_thread is None or not _selection_thread.is_alive():
            _selection_thread = threading.Thread(target=_write_selections, daemon=True)
            _selection_thread.start()
    try:
        _selection_jobs.put_nowait(job)
        return True
    except queue.Full:
        return False
