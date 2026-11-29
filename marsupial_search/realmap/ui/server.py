"""The map builder's HTTP server: the standard library's threaded server, JSON in and out, the page and
its script from ``static/``. Listens on 127.0.0.1 only (it runs the pipeline and writes map folders).

Routes (``<name>`` is a folder in ``maps/``)::

    GET  /                                  the page
    GET  /static/<file>                     its script and styles
    GET  /api/config                        imagery presets, defaults
    GET  /api/maps                          the map folders
    POST /api/maps                          a new map: area.yaml from a lon/lat box, and its build job
    GET  /api/maps/<name>                   one folder: files, extent, area.yaml
    POST /api/maps/<name>/build             rebuild ({"refetch": bool, "force": bool})
    POST /api/maps/<name>/check             write report.md and preview.png ({"object", "seed"})
    POST /api/maps/<name>/models            a local-model step ({"task", "model", "url", "object", "limit"})
    GET  /api/maps/<name>/preview?seed=&object=&prior=   the map as a mission loads it
    GET  /api/maps/<name>/edits             edits.geojson
    PUT  /api/maps/<name>/edits             replace it ({"features": [...]}), the old one kept
    GET  /api/maps/<name>/suggestions       suggestions.geojson
    PUT  /api/maps/<name>/suggestions       what is left to review
    GET  /api/maps/<name>/obstruction.png   obstruction.png, see-through
    GET  /api/maps/<name>/file/<file>       imagery.jpg, roads.geojson, report.md, ...
    GET  /api/jobs/<id>?since=<line>        a job's state and its output from that line
    POST /api/jobs/<id>/cancel
"""

from __future__ import annotations

import json
import mimetypes
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .service import MapService, UserError

STATIC = Path(__file__).parent / "static"
MAX_BODY = 20 * 1024 * 1024


def make_handler(service: MapService):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MapBuilder/1"

        def log_message(self, fmt, *args):  # quieter: errors only
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                super().log_message(fmt, *args)

        # ---------------------------------------------------- plumbing

        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=60" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise UserError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            try:
                doc = json.loads(raw or b"{}")
            except json.JSONDecodeError as e:
                raise UserError(f"not JSON: {e}")
            if not isinstance(doc, dict):
                raise UserError("the body must be a JSON object")
            return doc

        def _route(self, method: str) -> None:
            url = urllib.parse.urlsplit(self.path)
            q = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
            parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/") if p]
            try:
                if self.headers.get("Origin") and method != "GET":
                    origin = urllib.parse.urlsplit(self.headers["Origin"])
                    if origin.hostname not in ("127.0.0.1", "localhost", "::1"):
                        return self._json({"error": "cross-origin request refused"}, 403)
                self._dispatch(method, parts, q)
            except UserError as e:
                self._json({"error": str(e)}, 400)
            except KeyError as e:
                self._json({"error": f"not found: {e.args[0] if e.args else ''}"}, 404)
            except Exception as e:  # noqa: BLE001 - shown in the UI, with the trace in the terminal
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PUT(self):
            self._route("PUT")

        # ---------------------------------------------------- routes

        def _dispatch(self, method: str, parts: list[str], q: dict) -> None:
            if method == "GET" and not parts:
                return self._static("index.html")
            if method == "GET" and parts[0] == "static" and len(parts) == 2:
                return self._static(parts[1])
            if parts[:1] != ["api"]:
                raise KeyError(self.path)
            rest = parts[1:]
            if rest == ["config"] and method == "GET":
                from marsupial_search.realmap.imagery import PRESETS
                from marsupial_search.realmap.vlm import VLMConfig

                return self._json({"imagery": {k: v.get("attribution", "") for k, v in PRESETS.items()},
                                   "cell_m": 25.0, "max_side_m": 10_000, "vlm_url": VLMConfig.url,
                                   "vlm_model": VLMConfig.model, "maps_dir": str(service.maps_dir)})
            if rest == ["maps"]:
                if method == "GET":
                    return self._json(service.list_maps())
                if method == "POST":
                    return self._json(service.create_map(self._body()))
            if len(rest) >= 2 and rest[0] == "maps":
                name, sub = rest[1], rest[2:]
                if not sub and method == "GET":
                    return self._json(service.map_info(name))
                if sub == ["build"] and method == "POST":
                    b = self._body()
                    return self._json(service.build(name, bool(b.get("refetch")), bool(b.get("force"))).to_dict())
                if sub == ["check"] and method == "POST":
                    b = self._body()
                    return self._json(service.check(name, b.get("object") or "car", int(b.get("seed") or 0)).to_dict())
                if sub == ["models"] and method == "POST":
                    b = self._body()
                    return self._json(service.run_model(name, b.get("task", ""), b.get("model") or None,
                                                        b.get("url") or None, b.get("object") or "car",
                                                        b.get("limit") or None).to_dict())
                if sub == ["preview"] and method == "GET":
                    return self._json(service.preview(name, int(q.get("seed") or 0), q.get("object") or "car",
                                                      q.get("prior") or None))
                if sub == ["edits"]:
                    if method == "GET":
                        return self._json({"type": "FeatureCollection", "features": service.get_edits(name)})
                    if method == "PUT":
                        return self._json(service.save_edits(name, self._body().get("features")))
                if sub == ["suggestions"]:
                    if method == "GET":
                        return self._json({"type": "FeatureCollection", "features": service.get_suggestions(name)})
                    if method == "PUT":
                        return self._json(service.save_suggestions(name, self._body().get("features")))
                if sub == ["obstruction.png"] and method == "GET":
                    return self._send(200, service.obstruction_overlay(name), "image/png")
                if len(sub) == 2 and sub[0] == "file" and method == "GET":
                    body, ctype = service.folder_file(name, sub[1])
                    return self._send(200, body, ctype)
            if len(rest) >= 2 and rest[0] == "jobs":
                job_id = int(rest[1]) if rest[1].isdigit() else -1
                if len(rest) == 2 and method == "GET":
                    return self._json(service.jobs.get(job_id).to_dict(int(q.get("since") or 0)))
                if rest[2:] == ["cancel"] and method == "POST":
                    return self._json(service.jobs.cancel(job_id).to_dict())
            raise KeyError(f"{method} {self.path}")

        def _static(self, filename: str) -> None:
            path = (STATIC / filename).resolve()
            if path.parent != STATIC.resolve() or not path.is_file():
                raise KeyError(filename)
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._send(200, path.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text/") or
                                                       ctype.endswith("javascript") else ""))

    return Handler


def make_server(service: MapService, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the map builder serves this machine only (127.0.0.1)")
    server = ThreadingHTTPServer((host, port), make_handler(service))
    server.daemon_threads = True
    return server


def serve(service: MapService, port: int = 8765, open_browser: bool = True) -> None:
    server = make_server(service, port=port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"map builder: {url}  (maps in {service.maps_dir}; Ctrl-C to stop)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
        for job in service.jobs.jobs.values():
            if job.status == "running":
                service.jobs.cancel(job.id)
