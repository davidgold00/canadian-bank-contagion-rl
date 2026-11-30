"""Local preview of the saved site and its read-only provider refresh."""
import argparse,json,sys
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,unquote
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
class ReadOnlyHandler(SimpleHTTPRequestHandler):
    redirects = {item['source']: item['destination']
                 for item in json.loads((ROOT / 'vercel.json').read_text())['redirects']}

    def send_head(self):
        """Honor the publication redirects for both GET and HEAD."""
        url = urlsplit(self.path)
        destination = self.redirects.get(url.path.rstrip('/'))
        if destination:
            path, anchor, fragment = destination.partition('#')
            self.send_response(308)
            self.send_header('Location', path + ('?' + url.query if url.query else '') + anchor + fragment)
            self.end_headers()
            return None
        return super().send_head()
    def do_GET(self):
        # Resolve once per request; an in-flight request retains its complete release.
        release = self.server.release_pointer.resolve()
        if urlsplit(self.path).path == '/api/refresh':
            from api.refresh import send_refresh
            manifest = json.loads((release / 'snapshot-manifest.json').read_text())
            send_refresh(self, release / manifest['case_url'].strip('/') / 'case.json')
            return
        self.directory=str(release)
        super().do_GET()
    def do_HEAD(self):
        self.directory=str(self.server.release_pointer.resolve());super().do_HEAD()
    def translate_path(self,path):
        translated=Path(super().translate_path(path))
        if not translated.exists() and translated.with_suffix('.html').is_file():translated=translated.with_suffix('.html')
        return str(translated)
    def do_POST(self):self.send_error(405,'Read-only preview; use the authenticated owner CLI/workflow')
    def end_headers(self):
        self.send_header('Cache-Control','no-store');super().end_headers()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8000);p.add_argument('--directory',default='build/current');a=p.parse_args()
    directory=(ROOT/a.directory).absolute()
    if not directory.exists():sys.exit('Render a case first with python scripts/render_release.py')
    server=ThreadingHTTPServer(('127.0.0.1',a.port),ReadOnlyHandler);server.release_pointer=directory
    print(f'Read-only preview: http://127.0.0.1:{a.port}',flush=True);server.serve_forever()
