import glob
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import comfy_client as cc  # noqa: E402
from validate_workflow import validate  # noqa: E402

WORKFLOWS = sorted(glob.glob(os.path.join(ROOT, "workflows", "*.api.json")))


def load(name):
    with open(os.path.join(ROOT, "workflows", name), encoding="utf-8") as f:
        return json.load(f)


class TestShippedWorkflows(unittest.TestCase):
    def test_found(self):
        self.assertGreaterEqual(len(WORKFLOWS), 5)

    def test_all_valid(self):
        for path in WORKFLOWS:
            with self.subTest(path=os.path.basename(path)):
                with open(path, encoding="utf-8") as f:
                    self.assertEqual(validate(json.load(f)), [])

    def test_lora_rewired(self):
        g = load("txt2img_lora_sdxl.api.json")
        self.assertEqual(g["5"]["inputs"]["model"], ["8", 0])
        self.assertEqual(g["2"]["inputs"]["clip"], ["8", 1])

    def test_hires_two_passes(self):
        g = load("hires_fix_sdxl.api.json")
        self.assertEqual(len(cc.find_nodes(g, "KSampler")), 2)
        self.assertLess(g["9"]["inputs"]["denoise"], 1.0)


class TestValidator(unittest.TestCase):
    def test_missing_node(self):
        g = {"1": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "x"}}}
        self.assertTrue(any("missing node 9" in e for e in validate(g)))

    def test_slot_out_of_range(self):
        g = load("txt2img_sdxl.api.json")
        g["6"]["inputs"]["vae"] = ["1", 3]
        self.assertTrue(any("out of range" in e for e in validate(g)))

    def test_cycle(self):
        g = {
            "1": {"class_type": "Custom", "inputs": {"x": ["2", 0]}},
            "2": {"class_type": "Custom", "inputs": {"x": ["1", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }
        self.assertIn("graph contains a cycle", validate(g))

    def test_ui_format_rejected(self):
        self.assertIn("UI (editor) format", validate({"nodes": [], "links": []})[0])

    def test_no_output(self):
        g = load("txt2img_sdxl.api.json")
        del g["7"]
        self.assertTrue(any("no output node" in e for e in validate(g)))


class TestGraphHelpers(unittest.TestCase):
    def test_set_prompt_by_title(self):
        g = load("txt2img_sdxl.api.json")
        self.assertEqual(cc.set_prompt(g, "a cat"), "2")
        self.assertEqual(cc.set_prompt(g, "ugly", negative=True), "3")
        self.assertEqual(g["2"]["inputs"]["text"], "a cat")

    def test_set_prompt_fallback_order(self):
        g = load("txt2img_sdxl.api.json")
        for n in g.values():
            n.pop("_meta", None)
        self.assertEqual(cc.set_prompt(g, "a dog"), "2")

    def test_set_seed_all_samplers(self):
        g = load("hires_fix_sdxl.api.json")
        self.assertEqual(sorted(cc.set_seed(g, 99)), ["5", "9"])
        self.assertEqual(g["9"]["inputs"]["seed"], 99)

    def test_apply_set(self):
        g = load("txt2img_sdxl.api.json")
        cc.apply_set(g, "5.steps=12")
        cc.apply_set(g, "5.sampler_name=euler")
        self.assertEqual(g["5"]["inputs"]["steps"], 12)
        self.assertEqual(g["5"]["inputs"]["sampler_name"], "euler")
        with self.assertRaises(ValueError):
            cc.apply_set(g, "5steps=1")
        with self.assertRaises(KeyError):
            cc.apply_set(g, "99.steps=1")


class FakeComfy(BaseHTTPRequestHandler):
    queued = {}
    uploads = []

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        data = self.rfile.read(length)
        if self.path == "/prompt":
            payload = json.loads(data)
            assert "client_id" in payload and "prompt" in payload
            FakeComfy.queued["p1"] = payload["prompt"]
            self._json({"prompt_id": "p1", "number": 0, "node_errors": {}})
        elif self.path == "/upload/image":
            assert b'name="image"' in data
            FakeComfy.uploads.append(data)
            self._json({"name": "photo.png", "subfolder": "", "type": "input"})
        else:
            self._json({"error": "not found"}, 404)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/history/p1":
            self._json({"p1": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"7": {"images": [
                    {"filename": "txt2img_00001_.png", "subfolder": "", "type": "output"},
                    {"filename": "preview.png", "subfolder": "", "type": "temp"},
                ]}},
            }})
        elif url.path == "/view":
            q = parse_qs(url.query)
            body = ("IMG:" + q["filename"][0]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json({}, 404)


class TestClientAgainstFakeServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = HTTPServer(("127.0.0.1", 0), FakeComfy)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = os.path.join(tmp, "photo.png")
            with open(photo, "wb") as f:
                f.write(b"\x89PNG fake")
            args = cc.build_parser().parse_args([
                os.path.join(ROOT, "workflows", "img2img_sdxl.api.json"),
                "--server", self.url, "--prompt", "pencil sketch", "--seed", "5",
                "--image", f"4={photo}", "--set", "6.denoise=0.4", "--out", tmp,
            ])
            saved = cc.run(args)
            self.assertEqual([os.path.basename(p) for p in saved], ["txt2img_00001_.png"])
            with open(saved[0], "rb") as f:
                self.assertEqual(f.read(), b"IMG:txt2img_00001_.png")
        sent = FakeComfy.queued["p1"]
        self.assertEqual(sent["2"]["inputs"]["text"], "pencil sketch")
        self.assertEqual(sent["6"]["inputs"]["seed"], 5)
        self.assertEqual(sent["6"]["inputs"]["denoise"], 0.4)
        self.assertEqual(sent["4"]["inputs"]["image"], "photo.png")
        self.assertEqual(len(FakeComfy.uploads), 1)


if __name__ == "__main__":
    unittest.main()
