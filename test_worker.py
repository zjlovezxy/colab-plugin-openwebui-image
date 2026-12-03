import ast
import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path

import worker

PLUGIN_DIR = Path(__file__).parent


class TestManifest(unittest.TestCase):
    def test_plugin_toml_valid(self):
        manifest_path = PLUGIN_DIR / "plugin.toml"
        self.assertLessEqual(manifest_path.stat().st_size, 64 * 1024)
        with open(manifest_path, "rb") as f:
            m = tomllib.load(f)

        self.assertEqual(m["api"], 1)
        self.assertEqual(m["id"], "openwebui-image-chat")
        self.assertIn("hf_token", m["needs"])
        self.assertEqual(m["provision"]["accelerator"], "T4")
        self.assertEqual(m["run"]["script"], "worker.py")

        script_path = PLUGIN_DIR / m["run"]["script"]
        self.assertTrue(script_path.is_file())
        self.assertLessEqual(script_path.stat().st_size, 512 * 1024)

        ep = m["endpoints"][0]
        self.assertEqual(ep["id"], "webui")
        self.assertEqual(ep["port_input"], "port")
        self.assertEqual(ep["health"], "/health")
        self.assertEqual(ep["kind"], "http")


class TestWorkerAndServer(unittest.TestCase):
    def test_embedded_server_syntax(self):
        # Ensure SERVER_CODE embedded in worker.py is valid Python syntax
        tree = ast.parse(worker.SERVER_CODE)
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("extract_user_input", fn_names)
        self.assertIn("prepare_init_image", fn_names)
        self.assertIn("parse_prompt_flags", fn_names)

    def test_atomic_status_and_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            status_path = os.path.join(d, "status.json")
            orig_status = worker.STATUS_FILE
            orig_secrets = worker.SECRETS
            try:
                worker.STATUS_FILE = status_path
                worker.SECRETS = ["hf_secret_123"]
                worker.status("running", "download", "auth hf_secret_123 failed", progress=0.4)
                with open(status_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.assertEqual(data["state"], "running")
                self.assertEqual(data["message"], "auth *** failed")
            finally:
                worker.STATUS_FILE = orig_status
                worker.SECRETS = orig_secrets


if __name__ == "__main__":
    unittest.main()
