"""Persistent simulation process. Only draft objects and battle observations cross the pipe."""
from dataclasses import asdict
from multiprocessing import get_context
from time import monotonic

from draft_live import live_bans, prepare, refine


SHORT_DRAFT = 1.45
PICK_WINDOW = 10.
SKILL_WINDOW = 20.
FULL_DRAFT = PICK_WINDOW - 6.
FULL_BATTLE = SKILL_WINDOW - 13.5


def draft_seconds(elapsed, *, edited=False):
    # A late manual correction may still request a short independent comparison.
    if edited and elapsed>=FULL_DRAFT:
        return SHORT_DRAFT
    return max(.6,FULL_DRAFT-max(0.,elapsed))


def battle_seconds(row, fast):
    remaining = row.get('countdown')
    # Charge time spent finding the actor and the orb balance to this input.
    limit=min(FULL_BATTLE-max(0.,row.get("input_delay",0.)),
              3. if fast or not isinstance(remaining,(int,float)) else FULL_BATTLE)
    if row.get("quick_input"):
        limit=min(limit,.75 if row.get("short_inputs",0)>=2 else 1.15)
    elif row.get("actor_slot")=="ally-4":
        limit=min(limit,2.8)
    if isinstance(remaining,(int,float)):
        # A late first reliable digit must not start a whole new 20-second budget.
        limit=min(limit,(remaining-1)*.45,remaining-11.)
    return max(.6,limit)


def _serve(pipe,generation,advisor,layouts,fast):
    import sys
    if sys.platform == "win32":
        import ctypes
        # Give the foreground game the next time slice when both need a core.
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
    from coach_state import BattleAdvisor
    from coach_forecast import forecast
    battle=BattleAdvisor(advisor,layouts,fast=fast)
    try:
        pipe.send("ready")
        while True:
            message=pipe.recv()
            if message is None:
                return
            token,key,job,start,seconds=message
            def stale():
                return generation.value!=token
            def send(kind,value):
                if not stale():
                    pipe.send((token,kind,value))
            def cards(rows):
                return [asdict(v) for v in rows]
            if stale():
                continue
            try:
                if key[0]=="forecast":
                    value=forecast(battle,*job,deadline=start+seconds-.03,cancelled=stale)
                elif key[0]=="battle":
                    value=battle.advise(*job,deadline=start+seconds-.15,cancelled=stale)
                elif key[-1]:
                    value=cards(live_bans(advisor,job[1],start+seconds-.08,cancelled=stale))
                else:
                    draft=job[1]
                    advisor.refresh()
                    # The UI may preview cached names. Estimates require a fresh paired round.
                    screen=prepare(advisor,draft,use_cache=False,wide=seconds>=2.5)
                    if seconds<1.25 and len(screen.entries)>3:
                        # The late 0.6s budget often expires mid-column. Compare
                        # all three displayed species before considering variants.
                        from dataclasses import replace
                        shown={card.instance for card in screen.cards}
                        short=tuple(e for e in screen.entries if e[0].instance in shown)
                        if len(short)==3:
                            screen=replace(screen,entries=short)
                    result=refine(advisor,draft,screen,start+seconds-.08,cancelled=stale,
                                  publish=lambda rows:send("partial",cards(rows)))
                    value=cards(result)
                    if result is screen.cards:
                        reason=("未取得可比较阵容" if not screen.entries else
                                "限时内未完成一轮对照" if monotonic()>=start+seconds-.13 else
                                "没有完整的配对结果")
                        value=[dict(row,score=None,samples=0,tag=reason+"·"+row["tag"]) for row in value]
                send("done",value)
            except Exception as exc:
                send("error",str(exc))
    except (EOFError,BrokenPipeError,OSError):
        pass
    finally:
        pipe.close()


class ComputeWorker:
    """The caller owns exactly one producer. No frames, Tk widgets or OCR sessions are transferred."""
    def __init__(self,advisor,layouts,*,fast=False):
        ctx=get_context("spawn")
        self.generation=ctx.Value("q",0)
        self.pipe,child=ctx.Pipe()
        self.process=ctx.Process(target=_serve,args=(child,self.generation,advisor,layouts,fast),
                                 name="coach-simulation",daemon=True)
        self.process.start()
        child.close()
        try:
            if not self.pipe.poll(15.) or self.pipe.recv()!="ready":
                raise RuntimeError("后台推演进程启动超时")
        except BaseException:
            self.close()
            raise

    def run(self,token,key,job,start,seconds,stale):
        if stale():
            return None
        self.pipe.send((token,key,job,start,seconds))
        latest=None
        limited=key[0]=="draft"
        while not stale():
            if key[0]=="forecast" and monotonic()>=start+seconds:
                return None
            if key[0]=="battle" and monotonic()>=start+seconds-.04:
                raise TimeoutError("本手已到时限，低置信")
            if limited and monotonic()>=start+seconds:
                return latest
            if not self.pipe.poll(.008):
                if not self.process.is_alive():
                    raise RuntimeError("后台推演进程已退出")
                continue
            reply,stage,value=self.pipe.recv()
            if reply!=token:
                continue
            if stage=="error":
                raise RuntimeError(value)
            if stage=="done":
                return value
            latest=value
        return None

    def close(self):
        self.generation.value=-1
        try:
            self.pipe.send(None)
        except (BrokenPipeError,EOFError,OSError):
            pass
        self.process.join(.4)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1.5)
        self.pipe.close()
        self.process.close()
