"""preflight.py against a fake Ollama HTTP server (passing and failing). No real server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import preflight
from core import profiles as P


class _Handler(BaseHTTPRequestHandler):
    models = []

    def do_GET(self):
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": m, "digest": "sha256:" + "ab" * 32} for m in self.models]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_ollama():
    servers = []

    def start(models):
        handler = type("H", (_Handler,), {"models": list(models)})
        srv = HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def _profile(host, **models):
    d = {
        "description": "t", "thresholds": {"anxiety": 0.2, "strictness": 0.6, "guilt": 0.7},
        "agencies": {a: {"model": models.get(a, "m:1"), "host": host, "temperature": 0.5}
                     for a in P.AGENCIES},
    }
    return P.resolve("t", {"t": d}, require_filled=False)


def _cache(tmp_path, name="sentence-transformers/emb"):
    snap = tmp_path / "hub" / ("models--" + name.replace("/", "--")) / "snapshots" / "abc"
    snap.mkdir(parents=True)
    return {"HF_HUB_CACHE": str(tmp_path / "hub")}


def test_all_checks_pass_against_a_server_that_has_every_model(fake_ollama, tmp_path):
    host = fake_ollama(["m:1", "x:latest"])
    prof = _profile(host, id="x")
    res = preflight.run_checks(prof, embed_model="emb", chroma_path=tmp_path, environ=_cache(tmp_path))
    assert all(ok for ok, _ in res), res
    assert any("model x on" in l for _, l in res)          # bare name matched its :latest


def test_a_missing_model_fails_and_is_named(fake_ollama, tmp_path):
    host = fake_ollama(["m:1"])
    prof = _profile(host, superego="llama2:7b-chat")
    res = preflight.run_checks(prof, embed_model="emb", chroma_path=tmp_path, environ=_cache(tmp_path))
    failed = [l for ok, l in res if not ok]
    assert len(failed) == 1
    assert "llama2:7b-chat" in failed[0] and "not in the Ollama store" in failed[0] and "superego" in failed[0]


def test_unreachable_host_fails_the_host_and_every_model_on_it(tmp_path):
    prof = _profile("http://127.0.0.1:9", id="a", superego="b")
    res = preflight.run_checks(prof, embed_model="emb", chroma_path=tmp_path, environ=_cache(tmp_path),
                               tags_fn=lambda h: preflight.fetch_tags(h, timeout=0.5))
    failed = [l for ok, l in res if not ok]
    assert any("no answer from /api/tags" in l for l in failed)
    assert any("model a on" in l and "host did not answer" in l for l in failed)


def test_empty_slot_fails_and_names_the_agency(fake_ollama, tmp_path):
    host = fake_ollama(["m:1"])
    prof = _profile(host, superego="")
    res = preflight.run_checks(prof, embed_model="emb", chroma_path=tmp_path, environ=_cache(tmp_path))
    assert any((not ok) and "agency 'superego' has no model" in l for ok, l in res)


def test_embedder_missing_from_cache_and_missing_chroma_path_fail(fake_ollama, tmp_path):
    host = fake_ollama(["m:1"])
    prof = _profile(host)
    res = preflight.run_checks(prof, embed_model="emb", chroma_path=tmp_path / "nope",
                               environ={"HF_HUB_CACHE": str(tmp_path / "empty")})
    failed = [l for ok, l in res if not ok]
    assert any(l.startswith("FAIL embedder emb") for l in failed)
    assert any(l.startswith("FAIL chroma path") for l in failed)


def test_two_hosts_are_each_checked(fake_ollama, tmp_path):
    a, b = fake_ollama(["m:1"]), fake_ollama(["other:1"])
    d = {"description": "t", "thresholds": {"anxiety": 0.2, "strictness": 0.6, "guilt": 0.7},
         "agencies": {x: {"model": "m:1", "host": a} for x in P.AGENCIES}}
    d["agencies"]["superego"] = {"model": "m:1", "host": b}
    prof = P.resolve("t", {"t": d})
    res = preflight.run_checks(prof, embed_model="emb", chroma_path=tmp_path, environ=_cache(tmp_path))
    failed = [l for ok, l in res if not ok]
    assert len(failed) == 1 and b in failed[0] and "m:1" in failed[0]


def test_main_exit_code_is_nonzero_on_failure_and_prints_one_line_per_check(capsys, tmp_path, monkeypatch):
    f = tmp_path / "profiles.json"
    doc = P.read_json(P.PROFILES_PATH)
    f.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(preflight, "fetch_tags", lambda host, timeout=5: (_ for _ in ()).throw(OSError("down")))
    rc = preflight.main(["--profile", "swap-both", "--profiles-file", str(f)])
    out = capsys.readouterr().out.splitlines()
    assert rc == 1
    assert out[0] == "preflight for profile 'swap-both'"
    assert out[-1].startswith("FAIL:")
    assert any("FAIL model dm-id-abl" in l for l in out)
