"""v0.9.20 — Tests de la reprise après coupure réseau (fetch_gaia._retry), sur un faux serveur TAP/UWS local
qui ferme des connexions sans répondre. Lancer depuis la racine : python tests/test_tap_retry.py"""
import importlib, os, sys, tempfile, threading, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console Windows (cp1252)

JOBS = {}; COUPER = {}; VUS = {}
CSV = lambda n: ("source_id,ra\n" + "".join(f"{i},1.0\n" for i in range(1, n + 1))).encode()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _coupe(self, cle):
        VUS[cle] = VUS.get(cle, 0) + 1
        if COUPER.get(cle, 0) == "toujours" or VUS[cle] <= COUPER.get(cle, 0):
            self.close_connection = True; return True          # connexion fermée sans réponse
        return False
    def _send(self, code, body=b"", headers=()):
        self.send_response(code)
        for k, v in headers: self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        body = {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()).items()}
        if self.path == "/tap-server/login": return self._send(200, b"OK", [("Set-Cookie", "JSESSIONID=s1; Path=/")])
        if self.path == "/tap-server/tap/sync":
            if "COUNT(*)" in body.get("QUERY", ""):
                if self._coupe("comptage"): return
                return self._send(200, b"n\n4\n")
            return self._send(408, b"<VOTABLE>Job timeout/aborted.</VOTABLE>")
        if self.path == "/tap-server/tap/async":
            if self._coupe("creation"): return
            j = f"J{len(JOBS) + 1}"; JOBS[j] = {"polls": 0, "supprime": False}
            return self._send(303, b"", [("Location", f"http://127.0.0.1:{srv.server_address[1]}/tap-server/tap/async/{j}")])
        j = self.path.rsplit("/", 1)[-1]
        if j in JOBS and body.get("ACTION") == "DELETE":
            JOBS[j]["supprime"] = True; return self._send(303, b"", [("Location", "/tap-server/tap/async")])
        self._send(404)
    def do_GET(self):
        parts = self.path.split("/"); j = parts[4] if len(parts) > 4 else ""
        if j not in JOBS: return self._send(404)
        if self.path.endswith("/phase"):
            if self._coupe("phase"): return
            JOBS[j]["polls"] += 1; return self._send(200, b"EXECUTING" if JOBS[j]["polls"] < 2 else b"COMPLETED")
        if self.path.endswith("/results/result"):
            if self._coupe("resultat"): return
            return self._send(200, CSV(4))
        self._send(404)

srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ.update(WBT_TAP_URL=f"http://127.0.0.1:{srv.server_address[1]}/tap-server/tap/sync", WBT_TAP_USER="u",
                  WBT_TAP_PASSWORD="p", WBT_TAP_ASYNC="1")
import fetch_gaia as fg
fg = importlib.reload(fg); fg.RETRY_WAIT = 0.01; fg._async.__defaults__ = (3600, 0.01)

def raz(**c): JOBS.clear(); VUS.clear(); COUPER.clear(); COUPER.update(c)

# 1. coupures ponctuelles à chaque étape : la tranche arrive complète, un seul job créé, job supprimé
raz(creation=1, phase=2, resultat=1, comptage=1); d = tempfile.mkdtemp()
fg.fetch_range("dr4", 10.0, 10.3, d)
f = os.path.join(d, "dr4_10.000000_10.300000.csv")
assert os.path.exists(f) and open(f, "rb").read() == CSV(4), "tranche non écrite malgré des coupures ponctuelles"
assert len(JOBS) == 1 and JOBS["J1"]["supprime"], f"jobs : {JOBS}"
assert VUS["phase"] >= 3 and VUS["resultat"] == 2 and VUS["comptage"] == 2 and VUS["creation"] == 2, VUS

# 2. coupure persistante : erreur réseau après RETRY_TRIES essais, aucun fichier, job supprimé quand même
raz(phase="toujours"); d = tempfile.mkdtemp()
try: fg.fetch_range("dr4", 10.0, 10.3, d); raise AssertionError("coupure persistante non remontée")
except fg.NET_ERR: pass
assert VUS["phase"] == fg.RETRY_TRIES and not os.listdir(d) and JOBS["J1"]["supprime"], (VUS, JOBS)

# 3. une erreur HTTP n'est pas une coupure : pas de nouvel essai (408 synchrone, une seule requête)
os.environ.pop("WBT_TAP_ASYNC"); fg = importlib.reload(fg); fg.RETRY_WAIT = 0.01; raz()
try: fg._sync("SELECT source_id FROM x"); raise AssertionError("408 non remonté")
except RuntimeError as e: assert "408" in str(e)

# 4. comptages synchrones : une coupure est reprise
raz(comptage=3); assert fg.slice_count("dr4", 10.0, 10.3) == 4 and VUS["comptage"] == 4, VUS

srv.shutdown(); print("test_tap_retry : 4 cas OK")
