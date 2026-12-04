"""v0.9.19 — Tests du mode asynchrone (fetch_gaia._async, WBT_TAP_ASYNC=1), sur un faux serveur TAP/UWS local.
Lancer depuis la racine : python tests/test_tap_async.py"""
import importlib, os, sys, tempfile, threading, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console Windows (cp1252)

LOG = []; JOBS = {}; MODE = {"phase_finale": "COMPLETED", "lignes": 3, "sync_408": True}
CSV = lambda n: ("source_id,ra\n" + "".join(f"{i},1.0\n" for i in range(1, n + 1))).encode()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body=b"", headers=()):
        self.send_response(code)
        for k, v in headers: self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        body = {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()).items()}
        LOG.append(("POST", self.path, body))
        if self.path == "/tap-server/login":
            return self._send(200, b"OK", [("Set-Cookie", "JSESSIONID=s1; Path=/")])
        if self.path == "/tap-server/tap/sync":
            if "COUNT(*)" in body.get("QUERY", ""): return self._send(200, f"n\n{MODE['lignes']}\n".encode())
            if MODE["sync_408"]: return self._send(408, b"<VOTABLE>Job timeout/aborted.</VOTABLE>")
            return self._send(200, CSV(MODE["lignes"]))
        if self.path == "/tap-server/tap/async":
            assert body.get("PHASE") == "RUN" and body.get("FORMAT") == "csv", body
            j = f"J{len(JOBS) + 1}"; JOBS[j] = {"polls": 0, "supprime": False}
            return self._send(303, b"", [("Location", f"http://127.0.0.1:{srv.server_address[1]}/tap-server/tap/async/{j}")])
        j = self.path.rsplit("/", 1)[-1]
        if j in JOBS and body.get("ACTION") == "DELETE":
            JOBS[j]["supprime"] = True; return self._send(303, b"", [("Location", "/tap-server/tap/async")])
        self._send(404)
    def do_GET(self):
        LOG.append(("GET", self.path, None)); parts = self.path.split("/")
        j = parts[4] if len(parts) > 4 else ""
        if j not in JOBS: return self._send(404)
        if self.path.endswith("/phase"):
            JOBS[j]["polls"] += 1
            return self._send(200, (b"EXECUTING" if JOBS[j]["polls"] < 2 else MODE["phase_finale"].encode()))
        if self.path.endswith("/error"): return self._send(200, b"erreur simulee")
        if self.path.endswith("/results/result"): return self._send(200, CSV(MODE["lignes"]))
        self._send(404)

srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}/tap-server/tap/sync"

def charge(**env):
    for k in ("WBT_TAP_USER", "WBT_TAP_PASSWORD", "WBT_TAP_ASYNC"): os.environ.pop(k, None)
    os.environ["WBT_TAP_URL"] = URL; os.environ.update(env); LOG.clear(); JOBS.clear()
    import fetch_gaia; return importlib.reload(fetch_gaia)

# 1. asynchrone : résultat complet malgré un TAP synchrone en 408, job suivi puis supprimé, comptages restés synchrones
fg = charge(WBT_TAP_USER="u", WBT_TAP_PASSWORD="p", WBT_TAP_ASYNC="1"); fg._async.__defaults__ = (3600, 0.01)
MODE.update(phase_finale="COMPLETED", lignes=5, sync_408=True)
d = tempfile.mkdtemp(); fg.fetch_range("dr4", 10.0, 10.3, d)
f = os.path.join(d, "dr4_10.000000_10.300000.csv")
assert os.path.exists(f) and open(f, "rb").read() == CSV(5), "tranche asynchrone non écrite ou différente"
assert len(JOBS) == 1 and all(j["supprime"] for j in JOBS.values()), "job asynchrone non supprimé"
assert not any(p == "/tap-server/tap/sync" and "COUNT(*)" not in b.get("QUERY", "") for m, p, b in LOG if m == "POST"), \
    "requête de données envoyée en synchrone"
assert any(p == "/tap-server/tap/sync" and "COUNT(*)" in b.get("QUERY", "") for m, p, b in LOG if m == "POST"), "comptage non synchrone"

# 2. job en ERROR : exception explicite, aucun fichier écrit, job supprimé quand même
MODE.update(phase_finale="ERROR"); JOBS.clear(); d = tempfile.mkdtemp()
try: fg.fetch_range("dr4", 10.0, 10.3, d); raise AssertionError("phase ERROR non détectée")
except RuntimeError as e: assert "ERROR" in str(e) and "erreur simulee" in str(e), str(e)
assert not os.listdir(d) and all(j["supprime"] for j in JOBS.values()), "fichier écrit ou job non supprimé après ERROR"

# 3. sans WBT_TAP_ASYNC : comportement v0.9.18 inchangé (le 408 synchrone fait échouer la requête, aucun job créé)
fg = charge(WBT_TAP_USER="u", WBT_TAP_PASSWORD="p"); MODE.update(phase_finale="COMPLETED", sync_408=True)
assert not fg.ASYNC
try: fg._sync("SELECT source_id FROM gaiadr4.gaia_source"); raise AssertionError("408 synchrone non détecté")
except RuntimeError as e: assert "408" in str(e)
assert not JOBS, "job asynchrone créé sans WBT_TAP_ASYNC"
MODE.update(sync_408=False); assert fg._sync("SELECT source_id FROM x") == CSV(5), "mode synchrone cassé"

# 4. WBT_TAP_ASYNC sans compte : arrêt explicite dès l'import
try: charge(WBT_TAP_ASYNC="1"); raise AssertionError("asynchrone anonyme accepté")
except SystemExit as e: assert "WBT_TAP_USER" in str(e)

srv.shutdown(); print("test_tap_async : 4 cas OK")
