"""v0.9.18 — Tests de l'accès TAP authentifié (fetch_gaia._session), sur un faux serveur TAP local.
Lancer depuis la racine : python tests/test_tap_auth.py"""
import importlib, os, sys, threading, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console Windows (cp1252)

MDP = "mdp-de-test-7f3a"; LOG = []; ANONYME_SATURE = [False]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = urllib.parse.parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        cookie = self.headers.get("Cookie", "")
        LOG.append((self.path, {k: v[0] for k, v in body.items()}, cookie))
        if self.path == "/tap-server/login":
            if body.get("username") == ["emichon"] and body.get("password") == [MDP]:
                self.send_response(200); self.send_header("Set-Cookie", "JSESSIONID=sess42; Path=/"); self.end_headers(); self.wfile.write(b"OK")
            else:
                self.send_response(401); self.end_headers(); self.wfile.write(b"Unauthorized")
            return
        if self.path == "/tap-server/tap/sync":
            if "JSESSIONID=sess42" not in cookie and ANONYME_SATURE[0]:
                self.send_response(429); self.end_headers(); self.wfile.write(b"<html>User (anonymous) has reached the maximum</html>"); return
            q = body["QUERY"][0]
            out = b"n\n1234\n" if "COUNT(*)" in q else b"source_id,ra\n1,2.0\n"
            self.send_response(200); self.send_header("Content-Type", "text/csv"); self.end_headers(); self.wfile.write(out); return
        self.send_response(404); self.end_headers()

srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}/tap-server/tap/sync"

def charge(**env):
    for k in ("WBT_TAP_USER", "WBT_TAP_PASSWORD"): os.environ.pop(k, None)
    os.environ["WBT_TAP_URL"] = URL; os.environ.update(env); LOG.clear()
    import fetch_gaia; return importlib.reload(fetch_gaia)

# 1. sans WBT_TAP_USER : anonyme, aucune connexion, comportement inchangé
fg = charge(); ANONYME_SATURE[0] = False
assert not fg.AUTH and fg.server_count("dr4") == 1234, "accès anonyme cassé"
assert not any(p.endswith("/login") for p, _, _ in LOG), "connexion tentée sans WBT_TAP_USER"
ANONYME_SATURE[0] = True
try: fg.server_count("dr4"); raise AssertionError("la saturation anonyme aurait dû faire échouer le comptage")
except ValueError: pass

# 2. avec compte : une seule connexion, au bon endroit, puis requêtes porteuses du cookie, malgré la file anonyme saturée
fg = charge(WBT_TAP_USER="emichon", WBT_TAP_PASSWORD=MDP)
assert fg.AUTH and fg.server_count("dr4") == 1234 and fg.slice_count("dr4", 10, 20) == 1234, "accès authentifié cassé"
fg._sync("SELECT TOP 1 source_id FROM gaiadr4.gaia_source")
logins = [b for p, b, _ in LOG if p == "/tap-server/login"]
assert len(logins) == 1 and logins[0] == {"username": "emichon", "password": MDP}, f"connexion incorrecte : {len(logins)}"
syncs = [c for p, _, c in LOG if p.endswith("/sync")]
assert len(syncs) == 3 and all("JSESSIONID=sess42" in c for c in syncs), "requêtes TAP sans cookie de session"

# 3. le mot de passe n'est gardé nulle part dans le module ni dans la session
def contient(obj, vus=None):
    vus = vus or set()
    if id(obj) in vus: return False
    vus.add(id(obj))
    if isinstance(obj, str): return MDP in obj
    if isinstance(obj, dict): return any(contient(k, vus) or contient(v, vus) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set)): return any(contient(x, vus) for x in obj)
    return False
os.environ.pop("WBT_TAP_PASSWORD")
assert not contient({k: v for k, v in vars(fg).items() if not k.startswith("__")}), "mot de passe conservé dans le module"
assert not contient(vars(fg._S)) and not contient(dict(fg._S.headers)) and not contient(dict(fg._S.cookies)), "mot de passe conservé dans la session"

# 4. mauvais mot de passe : arrêt explicite, sans afficher le mot de passe
fg = charge(WBT_TAP_USER="emichon", WBT_TAP_PASSWORD="faux-faux")
try: fg.server_count("dr4"); raise AssertionError("mot de passe faux non détecté")
except SystemExit as e: assert "401" in str(e) and "faux-faux" not in str(e), "message d'arrêt incorrect"

srv.shutdown(); print("test_tap_auth : 4 cas OK")
