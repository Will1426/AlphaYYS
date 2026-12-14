"""Desktop-owned workers. UI callbacks never wait for OCR, training or process termination."""
import os
from pathlib import Path
from queue import Queue
import signal
import subprocess
import sys
from threading import Lock, Thread

from strategy_local import ROOT, exclusive

COACH_TITLE = "阴阳师 · 翻牌与出手参谋"


def python_console():
    exe = Path(sys.executable)
    return str(exe.with_name("python.exe")) if exe.name.lower()=="pythonw.exe" else str(exe)


def focus_coach():
    if os.name!="nt":
        return False
    import ctypes as ct
    from ctypes import wintypes as wt
    user=ct.WinDLL("user32",use_last_error=True)
    user.FindWindowW.argtypes=(wt.LPCWSTR,wt.LPCWSTR)
    user.FindWindowW.restype=wt.HWND
    hwnd=user.FindWindowW("TkTopLevel",COACH_TITLE)
    if hwnd:
        user.IsIconic.argtypes=(wt.HWND,)
        user.ShowWindow.argtypes=(wt.HWND,ct.c_int)
        user.SetForegroundWindow.argtypes=(wt.HWND,)
        if user.IsIconic(hwnd):
            user.ShowWindow(hwnd,9)
        user.SetForegroundWindow(hwnd)
    return bool(hwnd)


class WindowsJob:
    """Closing the handle also terminates descendants of our worker after a parent crash."""
    def __init__(self, process):
        import ctypes as ct
        from ctypes import wintypes as w
        from live_capture import bind
        class Limits(ct.Structure):
            _fields_=[("process_time",ct.c_int64),("job_time",ct.c_int64),("flags",w.DWORD),
                      ("min_working_set",ct.c_size_t),("max_working_set",ct.c_size_t),
                      ("process_limit",w.DWORD),("affinity",ct.c_size_t),("priority",w.DWORD),("schedule",w.DWORD)]
        class Extended(ct.Structure):
            _fields_=[("limits",Limits),("io",ct.c_uint64*6),("memory",ct.c_size_t*4)]
        kernel=ct.WinDLL("kernel32",use_last_error=True)
        create=bind(kernel,"CreateJobObjectW",w.HANDLE,ct.c_void_p,w.LPCWSTR)
        self.close_handle=bind(kernel,"CloseHandle",w.BOOL,w.HANDLE)
        self.terminate=bind(kernel,"TerminateJobObject",w.BOOL,w.HANDLE,w.UINT)
        configure=bind(kernel,"SetInformationJobObject",w.BOOL,w.HANDLE,ct.c_int,ct.c_void_p,w.DWORD)
        assign=bind(kernel,"AssignProcessToJobObject",w.BOOL,w.HANDLE,w.HANDLE)
        self.handle=create(None,None)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())
        limits=Extended()
        limits.limits.flags=0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not configure(self.handle,9,ct.byref(limits),ct.sizeof(limits)) or not assign(self.handle,int(process._handle)):
            error=ct.WinError(ct.get_last_error())
            self.close()
            raise error

    def stop(self):
        if self.handle:
            self.terminate(self.handle,2)

    def close(self):
        if self.handle:
            self.close_handle(self.handle)
            self.handle=None


class TaskController:
    def __init__(self,root=ROOT):
        self.root=Path(root)
        self.events=Queue()
        self.process=self.tree=self.work=None
        self.guard=Lock()
        self.stopping=False
        self.coach=None

    def start(self,mode,snapshot=None,*,command=None):
        from strategy_workflow import job_folder,clear_job
        with self.guard:
            if self.process is not None:
                return False
            with exclusive(self.root/"private/strategy-learning.lock") as available:
                if not available:
                    return False
            work=job_folder(self.root)
            argv=command or [python_console(),"-X","utf8","-u",str(ROOT/"strategy_app.py"),"--worker",mode,
                             "--root",str(self.root),"--job",str(work)]
            if snapshot and command is None:
                argv += ["--snapshot",str(snapshot)]
            env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
            env["ONMYOJI_LEARNING_TEMP"]=str(work)
            process=None
            tree=None
            try:
                process=subprocess.Popen(argv,cwd=self.root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace",bufsize=1,env=env,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0,start_new_session=os.name!="nt")
                # The worker waits for this line before importing modules or spawning children.
                tree=WindowsJob(process) if os.name=="nt" else None
                process.stdin.write("start\n")
                process.stdin.close()
            except BaseException:
                if tree:tree.close()
                if process:
                    process.kill()
                    process.wait()
                    process.stdout.close()
                    if not process.stdin.closed:process.stdin.close()
                clear_job(self.root,work)
                raise
            self.process,self.work,self.tree,self.stopping=process,work,tree,False
            Thread(target=self._read,args=(process,tree,work),name="strategy-log",daemon=True).start()
            return True

    def _read(self,process,tree,work):
        from strategy_workflow import clear_job
        try:
            with process.stdout:
                for line in process.stdout:
                    self.events.put(("line",line.rstrip()))
        finally:
            code=process.wait()
            with self.guard:
                stopped=self.stopping and code!=0
                if tree:tree.close()
                try:
                    clear_job(self.root,work)
                except OSError as exc:
                    self.events.put(("line",f"暂存清理将在稍后重试 · {exc}"))
                self.process=self.tree=self.work=None
                self.stopping=False
                self.events.put(("done",(code,stopped)))

    def stop(self):
        with self.guard:
            if self.process is None or self.stopping:
                return False
            self.stopping=True
            process,work=self.process,self.work
        Thread(target=self._stop,args=(process,work),name="strategy-stop",daemon=True).start()
        return True

    def _stop(self,process,work):
        with self.guard:
            if self.process is not process or process.poll() is not None or not work.is_dir():
                return
            try:
                (work/"stop").touch()
                with exclusive(work/"publish.lock") as can_stop:
                    if not can_stop:
                        self.events.put(("line","正在提交结果，完成本次原子写入后退出"))
                    elif self.tree:
                        self.tree.stop()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
            except (FileNotFoundError,ProcessLookupError):
                return

    def start_coach(self):
        if focus_coach():
            return False
        if self.coach and self.coach.poll() is None:
            return False
        with exclusive(self.root/"private/strategy-coach.lock") as available:
            if not available:
                focus_coach()
                return False
        # The sidebar has its own lifetime and owns the same lock when launched via coach.cmd.
        self.coach=subprocess.Popen([python_console(),"-X","utf8",str(self.root/"live_coach.py")],
                                    cwd=self.root,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        return True
