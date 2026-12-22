"""本机单用户演示。浏览器直接上传 CSV 字节，响应为报告包。"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
from threading import Lock
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from main import analyze

PAGE = """<!doctype html><meta charset=utf-8><title>居民用电分析</title>
<style>body{max-width:680px;margin:10vh auto;font:18px/1.7 system-ui;color:#153958}
button{padding:10px;background:#126963;color:white;border:none}</style>
<h1>居民用电分析与负荷预测 · V2.0</h1><p>上传 UCI 分号表或含 timestamp、electricity_consumption 的整点 CSV。
本机处理，下载分析报告与图表。至少 35 天的有效历史可尝试预测后续 24 小时，查看 next24.csv 和 prediction.png。</p>
<input id=file type=file accept=".csv,.txt"><button id=run>分析并下载</button><p id=statusText></p>
<script>
run.onclick=async()=>{
 const file=document.querySelector('input').files[0];
 if(!file)return;
 run.disabled=true;statusText.textContent='正在分析…';
 try{
 const res=await fetch('/analyze',{method:'POST',body:file});
 if(!res.ok)throw Error(await res.text());
 const a=document.createElement('a');a.href=URL.createObjectURL(await res.blob());
 a.download='analysis.zip';a.click();statusText.textContent='已生成报告包';
 setTimeout(()=>URL.revokeObjectURL(a.href),30000);
 }catch(e){statusText.textContent=e.message}finally{run.disabled=false}
}
</script>"""


class Handler(BaseHTTPRequestHandler):
    analysis_lock = Lock()
    timeout = 60

    def reply(self, status, body, mime="text/plain; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/analyze":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 180 * 1024**2:
                raise ValueError("文件大小须在 0 至 180 MiB 之间")
            with TemporaryDirectory() as tmp:
                src = Path(tmp) / "upload.csv"
                src.write_bytes(self.rfile.read(size))
                out = Path(tmp) / "result"
                # 保持网页可访问，同时避免并发调用绘图库和模型。
                with self.analysis_lock:
                    analyze(src, out, os.getenv("LOCAL_MODEL") or None)
                bundle = Path(tmp) / "analysis.zip"
                with ZipFile(bundle, "w", ZIP_DEFLATED) as z:
                    for f in out.iterdir():
                        z.write(f, f.name)
                self.reply(200, bundle.read_bytes(), "application/zip")
        except (ValueError, TypeError, OverflowError) as err:
            self.reply(400, str(err).encode())
        except Exception:
            self.reply(500, "分析失败，请检查本地模型、资源和文件格式".encode())


if __name__ == "__main__":
    port = int(os.getenv("ELECTRICITY_PORT", "8766"))
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"服务已启动 http://127.0.0.1:{port}/  按 Ctrl+C 停止", flush=True)
        server.serve_forever()

