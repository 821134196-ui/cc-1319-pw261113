"""HTTP layer tests using the stdlib server on an ephemeral port."""

import json
import threading
import unittest
import urllib.error
import urllib.request

from chain_service.faults import LatencyController
from chain_service.pipeline import PipelineConfig, build_service
from chain_service.server import create_server


class HttpTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = build_service(
            config=PipelineConfig(stage2_timeout_s=0.2, max_attempts=1,
                                  breaker_threshold=99),
            fault=LatencyController(),
        )
        cls.httpd = create_server(cls.service, host="127.0.0.1", port=0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        cls.service.close()

    def request(self, method: str, path: str, payload=None):
        url = self.base + path
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return resp.status, dict(resp.headers), body
        except urllib.error.HTTPError as e:
            body = json.loads(e.read().decode("utf-8"))
            return e.code, dict(e.headers), body

    def test_health_and_models(self):
        status, _h, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertIn("stable", body["profiles"])
        self.assertEqual(body["active_profile"], "stable")
        status, _h, models = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        names = [p["name"] for p in models["profiles"]]
        self.assertEqual(names, ["stable", "upgraded"])

    def test_infer_formal_over_http(self):
        status, _h, body = self.request("POST", "/v1/infer",
                                         {"text": "明天项目例会改到三点"})
        self.assertEqual(status, 200)
        self.assertEqual(body["kind"], "formal")
        self.assertIn(body["result"]["label"], ("risk", "safe"))

    def test_fallback_header_and_denied_504(self):
        self.request("POST", "/v1/admin/fault",
                     {"mode": "global_slow", "delay_s": 0.5})
        try:
            status, headers, body = self.request(
                "POST", "/v1/infer",
                {"text": "兼职刷单日结加微信", "fallback_allowed": True})
            self.assertEqual(status, 200)
            self.assertEqual(body["kind"], "fallback")
            self.assertEqual(headers.get("X-Degraded"), "fallback")
            self.assertIn("upper", body["result"]["certified_bound"])

            status, _h, body = self.request(
                "POST", "/v1/infer",
                {"text": "兼职刷单日结加微信", "fallback_allowed": False})
            self.assertEqual(status, 504)
            self.assertEqual(body["kind"], "error")
            self.assertEqual(body["error"]["code"], "STAGE2_TIMEOUT")
        finally:
            self.request("POST", "/v1/admin/fault", {"mode": "normal"})

    def test_strict_endpoint_never_returns_fallback(self):
        self.request("POST", "/v1/admin/fault",
                     {"mode": "global_slow", "delay_s": 0.4})
        try:
            status, _h, body = self.request(
                "POST", "/v1/strict", {"text": "严格端点测试文本"})
            self.assertEqual(status, 504)
            self.assertEqual(body["kind"], "error")
            self.assertEqual(body["error"]["code"], "STAGE2_TIMEOUT")
        finally:
            self.request("POST", "/v1/admin/fault", {"mode": "normal"})

    def test_root_index(self):
        status, _h, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("POST /v1/strict", body["endpoints"])

    def test_batch_partial_over_http(self):
        slow = "恭喜中奖点击链接领取"
        fast = "代码评审通过后合并"
        self.request("POST", "/v1/admin/fault",
                     {"mode": "partial", "texts": [slow], "delay_s": 0.5})
        try:
            status, _h, body = self.request("POST", "/v1/batch", {
                "items": [fast, slow, {"text": slow, "fallback_allowed": False}]})
            self.assertEqual(status, 200)
            self.assertEqual(len(body["results"]), 3)
            self.assertEqual(body["counts"], {"formal": 1, "fallback": 1, "error": 1})
        finally:
            self.request("POST", "/v1/admin/fault", {"mode": "normal"})

    def test_profile_switch_and_unknown_route(self):
        status, _h, body = self.request("POST", "/v1/admin/profile",
                                        {"profile": "upgraded"})
        self.assertEqual(status, 200)
        self.assertEqual(body["switched"], "upgraded")
        status, _h, body = self.request("POST", "/v1/infer",
                                         {"text": "版本切换后的测试文本"})
        self.assertTrue(body["profile"]["stage1"].endswith("@v2"))
        self.request("POST", "/v1/admin/profile", {"profile": "stable"})

        status, _h, _ = self.request("GET", "/no/such/path")
        self.assertEqual(status, 404)

    def test_bad_json_and_bad_profile(self):
        req = urllib.request.Request(
            f"{self.base}/v1/infer", data=b"{not json",
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=5)
            self.fail("expected 400")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)

        status, _h, body = self.request("POST", "/v1/admin/profile",
                                        {"profile": "nope"})
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "UNKNOWN_PROFILE")


if __name__ == "__main__":
    unittest.main()
