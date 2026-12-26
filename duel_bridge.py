"""Local arena-0.7 line protocol. No imports from the selected policy in the UI."""
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

FROZEN = getattr(sys, 'frozen', False)
APP = Path(sys.executable if FROZEN else __file__).resolve().parent
VERSION = 'arena-0.7'
LIMITS = {'start': 60, 'gear': 10, 'draft': 2, 'act': 2, 'finish': 2}
MAX_REPLY = 131072
WORKER = '--decision-process'


class PolicyError(RuntimeError):
    """Only user-readable, fixed diagnostics. Never echo a response or a file path."""


class PolicyTimeout(PolicyError):
    """The response deadline expired. This child has already been reaped."""


def directory():
    local = APP / '大脑'
    return local if FROZEN or local.exists() else APP.parent / '大脑'


def revision(folder=None):
    """Invalidate last session on a folder replacement, including a change of weights."""
    root = Path(folder or directory())
    if not (root / 'entry.py').is_file():
        raise PolicyError('找不到决策程序入口，请检查「大脑」文件夹是否完整（B01）')
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        digest.update(path.relative_to(root).as_posix().encode('utf8') + b'\0')
        with path.open('rb') as f:
            digest.update(hashlib.file_digest(f, 'sha256').digest())
    return digest.hexdigest()


def constrain():
    """Restrict only our process and its children. Prefer an efficient pair on hybrid CPUs."""
    for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['OPENCV_OPENCL_RUNTIME'] = 'disabled'
    if sys.platform != 'win32':
        return ()
    import ctypes as ct
    import struct
    k = ct.WinDLL('kernel32', use_last_error=True)
    available, system = ct.c_size_t(), ct.c_size_t()
    handle = ct.c_void_p(-1)
    if not k.GetProcessAffinityMask(handle, ct.byref(available), ct.byref(system)):
        return ()
    indices = [i for i in range(64) if available.value & (1 << i)]
    efficiency = {}
    try:
        length = ct.c_ulong()
        query = k.GetSystemCpuSetInformation
        query(None, 0, ct.byref(length), handle, 0)
        buf = ct.create_string_buffer(length.value)
        if query(buf, length.value, ct.byref(length), handle, 0):
            pos = 0
            while pos + 20 <= length.value:
                size, kind, _, group, index, core, _, _, power, flags = struct.unpack_from('<IIIH6B', buf, pos)
                if size < 20:
                    break
                if kind == group == 0:
                    efficiency[index] = (bool(flags & 1), power, core)
                pos += size
    except (AttributeError, OSError):
        pass
    chosen = []
    cores = set()
    for index in sorted(indices, key=lambda i: efficiency.get(i, (False, 256, i))):
        core = efficiency.get(index, (False, 256, index))[-1]
        if core not in cores and len(chosen) < 2:
            chosen.append(index)
            cores.add(core)
    if chosen and k.SetProcessAffinityMask(handle, ct.c_size_t(sum(1 << i for i in chosen))):
        return tuple(chosen)
    return ()


def worker_main():
    """The frozen windowed interpreter has no Python streams. Reopen its inherited pipes."""
    import runpy
    sys.dont_write_bytecode = True
    if sys.platform == 'win32':
        import ctypes as ct
        import msvcrt
        get = ct.WinDLL('kernel32').GetStdHandle
        get.restype = ct.c_void_p
        for attr, code, flags, mode in (('stdin', -10, os.O_RDONLY, 'r'),
                                        ('stdout', -11, os.O_WRONLY, 'w'),
                                        ('stderr', -12, os.O_WRONLY, 'w')):
            if getattr(sys, attr) is None:
                fd = msvcrt.open_osfhandle(get(code), flags | os.O_BINARY)
                stream = open(fd, mode, encoding='utf8', buffering=1)
                setattr(sys, attr, stream)
                setattr(sys, '__' + attr + '__', stream)
    folder = directory() if FROZEN else Path.cwd()
    script = folder / 'entry.py'
    sys.path.insert(0, str(folder))
    sys.argv = [str(script)]
    runpy.run_path(str(script), run_name='__main__')
    return 0


class Brain:
    """One request in flight. A broken or slow child cannot leave a stale choice queued."""
    def __init__(self, folder=None):
        self.folder = Path(folder or directory()).resolve()
        self.seq = 0
        self.proc = None
        self.sent = queue.Queue()
        self.received = queue.Queue()
        self.lock = threading.Lock()
        self.fault = threading.Event()
        self.diagnostic_count = 0

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def open(self):
        if self.proc:
            return
        if not (self.folder / 'entry.py').is_file():
            raise PolicyError('未找到决策程序。请将完整的「大脑」文件夹放回程序旁（B01）')
        exe = [sys.executable, WORKER] if FROZEN else [
            sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), WORKER]
        env = os.environ.copy()
        env.pop('DUEL_PRACTICE_DIR', None)
        env.pop('PYTHONPATH', None)
        for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[key] = '1'
        try:
            self.proc = p = subprocess.Popen(exe, cwd=self.folder, env=env, stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except OSError as exc:
            raise PolicyError('无法启动决策程序，请确认已完整解压且目录可读（B02）') from exc
        self.sent, self.received = queue.Queue(), queue.Queue()
        self.fault.clear()
        self.io = threading.Thread(target=self._pump, args=(p, self.sent, self.received), daemon=True)
        self.err = threading.Thread(target=self._diagnostics, args=(p,), daemon=True)
        self.io.start()
        self.err.start()

    @staticmethod
    def _pump(proc, outgoing, incoming):
        try:
            while (line := outgoing.get()) is not None:
                proc.stdin.write(line)
                proc.stdin.flush()
                reply = proc.stdout.readline(MAX_REPLY + 1)
                incoming.put(reply)
                if not reply or len(reply) > MAX_REPLY:
                    return
        except (OSError, ValueError):
            incoming.put(None)
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _diagnostics(self, proc):
        # Drain without storing text. The supplied entry reports internal fallback here.
        try:
            while line := proc.stderr.readline(4096):
                self.diagnostic_count += 1
                if b'Traceback (most recent call last)' in line:
                    self.fault.set()
        except (OSError, ValueError):
            pass

    def close(self):
        p, self.proc = self.proc, None
        if not p:
            return
        self.sent.put(None)
        try:
            p.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=2)
        self.io.join(timeout=1)
        self.err.join(timeout=1)
        for f in (p.stdout, p.stderr):
            f.close()

    def ask(self, op, data, *, timeout=None):
        with self.lock:
            if not self.proc:
                self.open()
            self.seq += 1
            request = dict(v=VERSION, id=self.seq, op=op, data=data)
            wait = LIMITS[op] if timeout is None else min(timeout, LIMITS[op])
            line = json.dumps(request, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
            self.sent.put(line + b'\n')
            try:
                raw = self.received.get(timeout=wait)
            except queue.Empty as exc:
                self.close()
                raise PolicyTimeout('决策程序响应超时，请重试。已清除过期建议（B03）') from exc
            try:
                if not raw or len(raw) > MAX_REPLY or not raw.endswith(b'\n') or self.fault.is_set():
                    raise ValueError
                obj = json.loads(raw.decode('utf8'))
                if (not isinstance(obj, dict) or obj.get('v') != VERSION or type(obj.get('id')) is not int
                        or obj['id'] != self.seq or not isinstance(obj.get('result'), dict)):
                    raise ValueError
                result = obj['result']
                if (op == 'start' and result.get('ready') is not True
                        or op == 'finish' and result.get('ack') is not True
                        or op == 'gear' and not isinstance(result.get('plan'), list)):
                    raise ValueError
                if op in ('act', 'draft'):
                    i = result.get('choice')
                    options = data['actions' if op == 'act' else 'options']
                    if type(i) is not int or not 0 <= i < len(options):
                        raise ValueError
                return result
            except (ValueError, KeyError, TypeError, RecursionError) as exc:
                self.close()
                raise PolicyError('决策程序返回异常，本次未采用。请检查接口版本或重新解压（B04）') from exc

    def begin(self, account):
        self.ask('start', {'training': False, 'practice': False})
        return self.ask('gear', account)['plan']

    def finish(self, turns, outcome='unscored', events=()):
        return self.ask('finish', dict(outcome=outcome, turns=turns, reason='end', events=list(events)))


if __name__ == '__main__' and sys.argv[1:] == [WORKER]:
    raise SystemExit(worker_main())

