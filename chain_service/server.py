"""Dependency-free HTTP serving layer (``http.server`` + threading).

Run::

    python3 -m chain_service.server --host 127.0.0.1 --port 8080

Endpoints
---------
GET  /health                     service + governance snapshot
GET  /v1/models                  versioned profiles
GET  /v1/policy                  fallback admission rules
GET  /v1/cache/stats             stage-1 / result cache + governance stats
POST /v1/infer                   {"text": ..., "fallback_allowed": true,
                                  "strict": false}
POST /v1/batch                   {"items": [text | {"text", "fallback_allowed"}]}
POST /v1/admin/profile           {"profile": "stable|upgraded"}
POST /v1/admin/fault             {"mode": "normal|global_slow|partial|hold|release",
                                  "delay_s": 0.6, "texts": [...]}
POST /v1/admin/breaker/reset     {}
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from .pipeline import ChainService, PipelineConfig, build_service
from .faults import LatencyController


def status_for_error(code: str) -> int:
    return {
        "BAD_REQUEST": 400,
        "STAGE2_TIMEOUT": 504,
        "STAGE2_OVERLOADED": 503,
        "CIRCUIT_OPEN": 503,
        "STAGE2_ERROR": 500,
        "STAGE2_FAILED": 504,
    }.get(code, 500)


def make_handler(service: ChainService):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ChainService/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Concise single-line access log to stderr.
            try:
                print(f"[http] {self.address_string()} {fmt % args}", flush=True)
            except Exception:
                pass

        # ---- helpers --------------------------------------------------
        def _send_json(self, obj: Dict[str, Any], status: int = 200,
                       extra_headers: Optional[Dict[str, str]] = None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise ValueError(f"invalid JSON body: {e}")
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        # ---- routing --------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path == "/" or path == "/index":
                    self._send_json({
                        "service": "chain-two-small-models",
                        "endpoints": ["GET /health", "GET /v1/models",
                                      "GET /v1/policy", "GET /v1/cache/stats",
                                      "POST /v1/infer", "POST /v1/strict",
                                      "POST /v1/batch", "POST /v1/admin/profile",
                                      "POST /v1/admin/fault",
                                      "POST /v1/admin/breaker/reset"],
                        "usage": "POST /v1/infer with {\"text\": \"...\"}",
                        **service.registry.describe(),
                    })
                elif path == "/health":
                    self._send_json({"ok": True, "service": "chain-two-small-models",
                                     **service.stats()})
                elif path == "/v1/models":
                    self._send_json(service.registry.describe())
                elif path == "/v1/policy":
                    self._send_json(service.policy.describe())
                elif path == "/v1/cache/stats":
                    st = service.stats()
                    self._send_json({"stage1_cache": st["stage1_cache"],
                                     "result_cache": st["result_cache"],
                                     "gateway": st["gateway"],
                                     "retry_budget": st["retry_budget"],
                                     "breaker": st["breaker"]})
                else:
                    self._send_json({"error": {"code": "NOT_FOUND",
                                               "message": path}}, status=404)
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": {"code": "INTERNAL", "message": str(e)}},
                                status=500)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                data = self._read_json()
            except ValueError as e:
                self._send_json({"error": {"code": "BAD_REQUEST", "message": str(e)}},
                                status=400)
                return
            try:
                if path == "/v1/infer":
                    self._handle_infer(data)
                elif path == "/v1/strict":
                    # Dedicated strict/audit surface: fallback is never allowed.
                    self._handle_infer(data, force_strict=True)
                elif path == "/v1/batch":
                    self._handle_batch(data)
                elif path == "/v1/admin/profile":
                    name = data.get("profile")
                    if not name:
                        raise ValueError("missing 'profile'")
                    prof = service.registry.switch(name)
                    self._send_json({"switched": prof.name, "profile": prof.describe(),
                                     "registry": service.registry.describe()})
                elif path == "/v1/admin/fault":
                    self._handle_fault(data)
                elif path == "/v1/admin/breaker/reset":
                    service.breaker.reset()
                    self._send_json({"breaker": service.breaker.snapshot()})
                else:
                    self._send_json({"error": {"code": "NOT_FOUND", "message": path}},
                                    status=404)
            except KeyError as e:
                self._send_json({"error": {"code": "UNKNOWN_PROFILE", "message": str(e)}},
                                status=404)
            except ValueError as e:
                self._send_json({"error": {"code": "BAD_REQUEST", "message": str(e)}},
                                status=400)
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": {"code": "INTERNAL",
                                           "message": f"{type(e).__name__}: {e}"}},
                                status=500)

        # ---- endpoint handlers ----------------------------------------
        def _handle_infer(self, data: Dict[str, Any], force_strict: bool = False) -> None:
            text = data.get("text")
            resp = service.infer(
                text,
                fallback_allowed=data.get("fallback_allowed"),
                strict=force_strict or bool(data.get("strict", False)),
                request_id=data.get("request_id"),
            )
            d = resp.to_dict()
            if resp.kind == "formal":
                self._send_json(d, status=200)
            elif resp.kind == "fallback":
                upper = d["result"]["certified_bound"]["upper"]
                self._send_json(d, status=200,
                                extra_headers={"X-Degraded": "fallback",
                                               "X-Bound-Upper": str(upper)})
            else:
                code = (resp.error or {}).get("code", "STAGE2_FAILED")
                self._send_json(d, status=status_for_error(code))

        def _handle_batch(self, data: Dict[str, Any]) -> None:
            items = data.get("items")
            if not isinstance(items, list) or not items:
                raise ValueError("'items' must be a non-empty list")
            batch = service.infer_batch(
                items,
                fallback_allowed=data.get("fallback_allowed"),
                strict=bool(data.get("strict", False)),
                batch_id=data.get("batch_id"),
            )
            self._send_json(batch.to_dict(), status=200)

        def _handle_fault(self, data: Dict[str, Any]) -> None:
            mode = data.get("mode", "normal")
            fault: LatencyController = service.fault
            if mode == "normal":
                fault.set_normal(base_delay_s=data.get("base_delay_s", 0.0))
            elif mode == "global_slow":
                fault.set_global_slow(float(data.get("delay_s", 0.6)))
            elif mode == "partial":
                texts = data.get("texts") or []
                if not isinstance(texts, list):
                    raise ValueError("'texts' must be a list of strings")
                fault.set_partial_slow([str(t) for t in texts],
                                       delay_s=float(data.get("delay_s", 0.6)))
            elif mode == "hold":
                fault.arm_hold(hold_max_s=float(data.get("hold_max_s", 5.0)))
            elif mode == "release":
                fault.release_hold()
            else:
                raise ValueError(f"unknown fault mode {mode!r}")
            self._send_json({"fault": fault.snapshot()})

    return Handler


def create_server(service: ChainService, host: str = "127.0.0.1",
                  port: int = 8080) -> ThreadingHTTPServer:
    handler = make_handler(service)
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    return httpd


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Two-model chained inference service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--artifact-dir", default=None)
    parser.add_argument("--stage2-timeout-s", type=float, default=0.25)
    args = parser.parse_args(argv)

    config = PipelineConfig(stage2_timeout_s=args.stage2_timeout_s)
    service = build_service(args.artifact_dir, config=config)
    httpd = create_server(service, args.host, args.port)
    print(f"[chain-service] listening on http://{args.host}:{args.port}")
    print(f"[chain-service] profiles: {service.registry.describe()}")
    print("[chain-service] POST /v1/infer  POST /v1/batch  "
          "POST /v1/admin/profile  POST /v1/admin/fault")
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\n[chain-service] shutting down ...")
    finally:
        httpd.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
