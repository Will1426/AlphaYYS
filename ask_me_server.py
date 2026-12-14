"""Local, resumable quick review of replay questions. Run with --open."""
import argparse
import errno
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import re
from pathlib import Path
import secrets
from threading import Timer
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener
import webbrowser

from ask_me_data import DEFAULT_QUEUE, SCOPES_ZH, ReviewDesk


class Handler(BaseHTTPRequestHandler):
    def send(self,status,content,mime):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(content)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self,status,value):
        self.send(status,json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8")

    def valid_host(self):
        port=self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}",f"localhost:{port}"}

    def video(self,qid,head=False):
        desk=self.server.desk
        path=desk.media[desk.by_id[qid]["video_sha256"]]
        with path.open("rb") as src:
            size=src.seek(0,2)
            start,end=0,size-1
            header=self.headers.get("Range")
            if header:
                match=re.fullmatch(r"bytes=(\d*)-(\d*)",header.strip())
                left,right=match.groups() if match else ("","")
                if left:
                    start=int(left)
                    end=min(end,int(right)) if right else end
                elif right and int(right)>0:
                    start=max(0,size-int(right))
                else:
                    start=size
                if start>end or start>=size:
                    self.send_response(416)
                    self.send_header("Content-Range",f"bytes */{size}")
                    self.send_header("Content-Length","0")
                    self.end_headers()
                    return
            self.send_response(206 if header else 200)
            self.send_header("Content-Type",mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Length",str(end-start+1))
            self.send_header("Cache-Control","private, no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            if header:
                self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head:
                return
            src.seek(start)
            remaining=end-start+1
            try:
                while remaining:
                    part=src.read(min(131072,remaining))
                    if not part:
                        break
                    self.wfile.write(part)
                    remaining-=len(part)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                pass  # Browsers cancel a byte range when the reviewer seeks.

    def do_HEAD(self):
        path=urlsplit(self.path).path
        if self.valid_host() and path.startswith("/video/") and path[7:] in self.server.desk.by_id:
            return self.video(path[7:],True)
        self.send_error(404)

    def do_GET(self):
        if not self.valid_host():
            return self.send_json(403,{"error":"仅限本机访问"})
        req=urlsplit(self.path)
        desk=self.server.desk
        try:
            if req.path=="/":
                self.send(200,Path(__file__).with_name("ask_me.html").read_bytes(),"text/html; charset=utf-8")
            elif req.path=="/ask_me_review.js":
                self.send(200,Path(__file__).with_name("ask_me_review.js").read_bytes(),"text/javascript; charset=utf-8")
            elif req.path.startswith("/video/"):
                self.video(req.path[7:])
            elif req.path=="/api/start":
                self.send_json(200,{"words":desk.words,"scopes":SCOPES_ZH,"progress":desk.progress(),
                               "summon_target_owners":desk.summon_target_owners,
                               "skills_by_owner":{owner:list(rows) for owner,rows in desk.by_owner.items()},
                               "queue":desk.queue.name,"token":self.server.token,"instance":desk.instance,
                               "supports_classification":True,"supports_turn_side":True})
            elif req.path=="/api/question":
                i=int(parse_qs(req.query)["index"][0])
                self.send_json(200,desk.item(i))
            elif req.path.startswith("/frame/"):
                _,_,qid,role=req.path.split("/")
                q=desk.by_id[qid]
                if role=="native":
                    import cv2 as cv
                    number=int(parse_qs(req.query)["n"][0])
                    desk.review_frame(q,number)
                    ok,data=cv.imencode(".jpg",desk.frame(q["video_sha256"],number))
                    if not ok:
                        raise ValueError("原帧编码失败")
                    self.send(200,data.tobytes(),"image/jpeg")
                else:
                    self.send(200,desk.image(q,role),"image/png")
            else:
                self.send_json(404,{"error":"找不到资源"})
        except (ValueError,KeyError,IndexError,OSError) as exc:
            self.send_json(400,{"error":str(exc)})

    def do_POST(self):
        if (not self.valid_host() or self.headers.get("Origin") not in {None,"http://"+self.headers.get("Host","")} or
                not secrets.compare_digest(self.headers.get("X-Review-Token",""),self.server.token)):
            return self.send_json(403,{"error":"请求来源无效"})
        if self.path!="/api/answer":
            return self.send_json(404,{"error":"找不到资源"})
        try:
            length=int(self.headers.get("Content-Length","0"))
            if self.headers.get_content_type()!="application/json" or not 0<length<=16384:
                raise ValueError("需要 JSON 答案")
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict):
                raise ValueError("需要 JSON 对象")
            self.send_json(200,self.server.desk.save(body))
        except (ValueError,KeyError,IndexError,TypeError) as exc:
            self.send_json(400,{"error":str(exc)})

    def log_message(self,fmt,*args):
        if args and len(args)>1 and str(args[1]) not in {"200","206"}:
            super().log_message(fmt,*args)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address=False


def create_server(desk,port=8765):
    server=LocalServer(("127.0.0.1",port),Handler)
    server.desk=desk
    server.token=secrets.token_urlsafe(32)
    return server


def already_serving(port,instance):
    try:
        opener=build_opener(ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/start",timeout=2) as r:
            return json.loads(r.read(2_000_000)).get("instance")==instance
    except (OSError,ValueError,AttributeError):
        return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl",nargs="?",type=Path,help="自定义 ask-me JSONL")
    parser.add_argument("--queue",type=Path,help="指定题库，可替代位置参数")
    parser.add_argument("--video",type=Path,help="自定义题库对应的本地原片")
    parser.add_argument("--ledger",type=Path,help="人工账本路径")
    parser.add_argument("--port",type=int,default=8765,help="本地端口，0 为自动选择")
    parser.add_argument("--open",action="store_true",help="打开默认浏览器")
    args=parser.parse_args()
    if args.queue and args.jsonl:
        parser.error("请只指定一个题库")
    try:
        desk=ReviewDesk(args.queue or args.jsonl or DEFAULT_QUEUE,video=args.video,ledger=args.ledger)
        try:
            server=create_server(desk,args.port)
        except OSError as exc:
            if exc.errno not in {errno.EADDRINUSE,10048} or not already_serving(args.port,desk.instance):
                raise
            url=f"http://127.0.0.1:{args.port}/"
            print(f"{url}  快审台已运行",flush=True)
            if args.open:
                webbrowser.open(url)
            return
    except (ValueError,OSError) as exc:
        parser.exit(1,str(exc)+"\n")
    # Preserve already-open tabs during an in-place local service update.
    handover=os.environ.pop("ONMYOJI_REVIEW_RELOAD_TOKEN","")
    if re.fullmatch(r"[A-Za-z0-9_-]{43}",handover):
        server.token=handover
    url=f"http://127.0.0.1:{server.server_port}/"
    print(f"{url}  {len(desk.questions)} 题  {desk.queue}",flush=True)
    if args.open:
        Timer(.1,partial(webbrowser.open,url)).start()
    try:
        with server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__=="__main__":
    main()
