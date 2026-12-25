"""Offline protocol fixtures only. Never invoke real provider CLIs."""
import json
import subprocess
import unittest
from unittest.mock import patch

from swoosh500 import plai_inventory as pi


def result(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def listing(*names):
    return result("name,size,creationDate\n" + "".join(
        f'"{name}",12,2026-12-24\n' for name in names))


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.cli = self.enterContext(patch.object(pi.subprocess, "run"))

    def test_whitelist_and_sources(self):
        def fake(args, **kw):
            self.assertEqual(kw["stdin"], subprocess.DEVNULL)
            self.assertNotIn("shell", kw)
            if args[0] == "modal":
                self.assertEqual(args, ["modal", "volume", "ls", "swoosh-results", "/shadow-audit"])
                return result("┏━━━━┳━━━━┓\n┃ Path ┃ Type ┃ Size ┃\n┡━━━━╇━━━━┩\n"
                              "│ /shadow-audit/456242234.npz │ file │ 7 MiB │\n"
                              "│ 456242455.npz │ directory │ 1 MiB │\n"
                              "│ private.txt │ file │ 6 KiB │\n└────┴────┘")
            self.assertEqual(args[:3], ["kaggle", "kernels", "files"])
            self.assertEqual(args[4:], ["--csv", "--page-size", "200"])
            self.assertTrue(args[3].startswith("filippgezalov/"))
            return {
                "swoosh-plai-ten-v3": listing("inventory.json", "-227334855_456242152.mp4",
                                             "456242219.mp4", "private,video.mp4", "456242219.mp4.bak"),
                "swoosh-cloud-probe": listing("pari.mp4"),
                "swoosh-plai-twin-new-pilot": listing("pilot/pseudo/candidates.npz",
                                                      "pilot/pseudo/manifest.json"),
                "swoosh-plai-twin-six": listing("batch.json", "456242234/pseudo/candidates.npz",
                                                "456242455/pseudo/manifest.json", "456242234/manifest.json",
                                                "private/456242234/pseudo/manifest.json"),
                "swoosh-learning-extended-two": listing("456242208/pseudo/candidates.npz",
                                                        "456242208/pseudo/manifest.json"),
                "swoosh-shadow-v3": listing("shadow-ball.pt", "comparison.json", "private.txt"),
            }.get(args[3].split("/")[1], listing())

        self.cli.side_effect = fake
        report = pi.inventory()
        self.assertTrue(report["readOnly"])
        self.assertFalse(report["hashVerified"])
        self.assertNotIn("private", json.dumps(report))
        sources = report["sources"]
        video = sources["swoosh-plai-ten-v3"]
        self.assertEqual(len(video["matches"]), 10)
        self.assertEqual(video["files"], ["-227334855_456242152.mp4", "456242219.mp4", "inventory.json"])
        self.assertEqual(video["matches"]["456242154"]["status"], "absent")
        self.assertEqual(sources["swoosh-cloud-probe"]["matches"]["456242150"]["files"], ["pari.mp4"])
        self.assertEqual(sources["swoosh-plai-twin-new-pilot"]["matches"]["456242152"]["status"], "present")
        six = sources["swoosh-plai-twin-six"]["matches"]
        self.assertEqual(six["456242234"]["status"], "incomplete")
        self.assertEqual(six["456242234"]["missing"], ["manifest.json"])
        self.assertEqual(six["456242455"]["missing"], ["candidates.npz"])
        self.assertEqual(six["456242208"]["status"], "absent")
        self.assertEqual(sources["swoosh-learning-extended-two"]["matches"]["456242208"]["status"], "present")
        self.assertEqual(sources["swoosh-shadow-v3"]["missing"], [])
        self.assertEqual(sources[pi.VOLUME]["files"], ["456242234.npz"])
        self.assertEqual(sources[pi.VOLUME]["status"], "listed")

    def test_pagination_does_not_disclose_token(self):
        self.cli.side_effect = [
            result("Next Page Token = PRIVATE1\nfileName,size\n456242154/pseudo/manifest.json,9\n"),
            result("fileName,size\n456242154/pseudo/candidates.npz,21\n", "Next page token: PRIVATE2==\n"),
            listing("batch.json"),
        ]
        slug = "swoosh-learning-ten-minute-pilot"
        report = pi._report(slug, pi.KERNELS[slug], *pi._kaggle(slug))
        self.assertEqual(self.cli.call_args.args[0][-2:], ["--page-token", "PRIVATE2=="])
        self.assertEqual(report["matches"]["456242154"]["status"], "present")
        self.assertNotIn("PRIVATE", json.dumps(report))

    def test_unavailable_never_means_absent(self):
        for response, state in (
            (FileNotFoundError(), "cli_missing"),
            (subprocess.TimeoutExpired(["private"], 1), "unknown"),
            (result(stderr="401 Unauthorized: token PRIVATE", code=1), "auth_required"),
            (result(stderr="404 PRIVATE", code=1), "not_found"),
            (result(stderr="Bad option PRIVATE", code=2), "unknown"),
            (result("PRIVATE login required"), "unknown"),
            (result("name,size\nPRIVATE\n"), "unknown"),
            (result(""), "unknown"),
            (result("name,size\ntruncated PRIVATE"), "truncated"),
            (listing(*(f"PRIVATE{i}" for i in range(200))), "truncated"),
        ):
            with self.subTest(state=state):
                self.cli.side_effect = [response] * (len(pi.KERNELS) + 1)
                report = pi.inventory()
                self.assertNotIn("PRIVATE", json.dumps(report))
                row = report["sources"]["swoosh-plai-ten-v3"]
                self.assertEqual(row["status"], state)
                self.assertIsNone(row["missing"])
                self.assertIsNone(row["matches"]["456242154"]["missing"])
                self.assertEqual(row["matches"]["456242154"]["status"], "unknown")

    def test_known_path_and_header_formats(self):
        self.cli.return_value = result(
            "Warning: Looks like you're using an outdated API Version.\n"
            "\ufeffsize,filePath\n33,/kaggle/working/456242190/pseudo/candidates.npz\n"
            "14,./456242190/pseudo/manifest.json\n")
        slug = "swoosh-plai-twin-three"
        report = pi._report(slug, pi.KERNELS[slug], *pi._kaggle(slug))
        self.assertEqual(report["matches"]["456242190"]["status"], "present")
        self.cli.return_value = result(
            "Path Type Size\n/shadow-audit/456242234.npz file 11MiB\n"
            "/shadow-audit/v3-shadow-ball.pt directory 0B\n")
        self.assertEqual(pi._modal(), ("listed", {"456242234.npz"}))

    def test_repeated_token_and_late_failure(self):
        page = result("name,size\nNext Page Token = private\n")
        self.cli.side_effect = [page, page]
        self.assertEqual(pi._kaggle("swoosh-plai-ten-v3")[0], "truncated")
        self.cli.side_effect = [page, result(stderr="403 Forbidden", code=1)]
        self.assertEqual(pi._kaggle("swoosh-plai-ten-v3")[0], "auth_required")

    def test_modal_plain_paths_and_truncation(self):
        self.cli.return_value = result("shadow-audit/456242455.npz\n/shadow-audit/v3-shadow-ball.pt\n")
        report = pi._report(pi.VOLUME, pi.MODAL_FILES, *pi._modal())
        self.assertEqual(report["missing"], ["456242234.npz"])
        self.cli.return_value = result("/shadow-audit/456242234.npz\n… 24 more results\n")
        report = pi._report(pi.VOLUME, pi.MODAL_FILES, *pi._modal())
        self.assertEqual(report["status"], "truncated")
        self.assertIsNone(report["missing"])


if __name__ == "__main__":
    unittest.main()
