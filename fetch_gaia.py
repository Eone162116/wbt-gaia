"""Téléchargement Gaia (DR3 ou DR4) robuste aux limites du TAP ESA anonyme.
- Requêtes synchrones (les jobs asynchrones anonymes sont tués à 60 s).
- Tranches de parallaxe à volume égal ; toute tranche qui atteint la limite de lignes (troncature silencieuse)
  est automatiquement coupée en deux, récursivement.
- Relançable : les tranches déjà présentes sont sautées. Parallélisable : M=3 R=0|1|2.
- fetch_extra() : récupère une table annexe (ex. all_source_flags) pour une liste de source_id seulement.
- v0.9.18 : accès authentifié facultatif (WBT_TAP_USER), parce que la file « anonymous » de l'archive ESA, commune à tous
  les accès anonymes (50 jobs), est restée saturée après l'ouverture de DR4 (HTTP 429 du 02/12 17:01 au 03/12 08:08).
  Mêmes requêtes, même serveur, mêmes contrôles de complétude ; seule change l'identité qui interroge.
- v0.9.19 : requêtes de données asynchrones facultatives (WBT_TAP_ASYNC=1, compte enregistré requis), parce que le TAP
  synchrone coupe les requêtes DR4 après environ 60 s. Mêmes requêtes ADQL, mêmes contrôles ; comptages inchangés.
- v0.9.20 : une coupure réseau (connexion fermée par le serveur, transfert interrompu, délai dépassé) n'abandonne plus
  la requête : la même requête HTTP est refaite (_retry), et un job asynchrone en cours est suivi jusqu'au bout au
  lieu d'être perdu. Aucune requête ADQL, aucun contrôle ne change.
Usage : python fetch_gaia.py [dr3|dr4]"""
import getpass, json, os, sys, time, requests, numpy as np, pandas as pd

CFG = json.load(open(os.path.join(os.path.dirname(__file__) or ".", "config_prereg.json"), encoding="utf-8"))
TAP_URL = os.environ.get("WBT_TAP_URL", CFG["tap"]["url"])   # v0.9.6 : plan B, miroir officiel si l'archive ESA est saturée
AUTH = bool(os.environ.get("WBT_TAP_USER"))                  # v0.9.18 : accès authentifié (consigné dans ACQUISITION)
_S = None

def _session():
    """v0.9.18 : session HTTP du TAP, ouverte une fois par processus. Anonyme par défaut. Si WBT_TAP_USER est défini,
    connexion au compte enregistré de l'archive : mot de passe lu dans WBT_TAP_PASSWORD, sinon saisi en masqué.
    Seul le cookie de session est gardé ; le mot de passe n'est ni affiché, ni consigné, ni écrit sur le disque."""
    global _S
    if _S is None:
        s = requests.Session()
        if AUTH:
            user = os.environ["WBT_TAP_USER"]
            pwd = os.environ.get("WBT_TAP_PASSWORD") or getpass.getpass(f"mot de passe de l'archive pour {user} : ")
            url = TAP_URL.rsplit("/tap/", 1)[0] + "/login"
            r = s.post(url, data=dict(username=user, password=pwd), timeout=120); pwd = None
            if r.status_code != 200 or not s.cookies:
                raise SystemExit(f"ARRÊT : connexion au TAP refusée (HTTP {r.status_code}) sur {url}. Vérifier WBT_TAP_USER et le mot de passe.")
            print(f"accès TAP authentifié : {user} sur {url}", flush=True)
        _S = s
    return _S

ASYNC = os.environ.get("WBT_TAP_ASYNC") == "1"              # v0.9.19 : requêtes de données en mode asynchrone (UWS)
if ASYNC and not AUTH:
    raise SystemExit("ARRÊT : WBT_TAP_ASYNC=1 exige un compte enregistré (WBT_TAP_USER).")

NET_ERR = (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError, requests.exceptions.Timeout)
RETRY_TRIES, RETRY_WAIT = 8, 10                               # v0.9.20

def _retry(fn, what):
    """v0.9.20 : refait une requête HTTP après une coupure réseau, jusqu'à RETRY_TRIES fois, RETRY_WAIT s d'écart.
    Mesure du 04/12 (v0.9.19, DR4) : 221 tentatives sur environ 270 perdues sur « Remote end closed connection
    without response », alors que le job continuait côté serveur ; 47 tranches en 4 h. Les erreurs HTTP et les contenus
    inattendus ne sont pas concernés : ils restent des erreurs, traitées comme avant."""
    for i in range(RETRY_TRIES):
        try: return fn()
        except NET_ERR as e:
            if i == RETRY_TRIES - 1: raise
            print(f"  coupure réseau ({what}) : {type(e).__name__} ; essai {i + 2}/{RETRY_TRIES} dans {RETRY_WAIT} s", flush=True)
            time.sleep(RETRY_WAIT)

def _async(query, timeout=3600, poll=5):
    """v0.9.19 : requête TAP asynchrone (UWS) pour le compte connecté. Le TAP synchrone de l'archive ESA coupe les
    requêtes DR4 après environ 60 s (HTTP 408 « Job timeout/aborted », ou réponse tronquée à 8192·k + 1 lignes), même
    pour 2 363 lignes (mesure du 04/12) ; en asynchrone, 68 182 lignes sont arrivées complètes en 246 s. Le job est
    créé en PHASE=RUN, suivi jusqu'à COMPLETED, son résultat lu, puis supprimé dans tous les cas (quota du compte)."""
    s = _session(); url = TAP_URL.rsplit("/", 1)[0] + "/async"
    r = _retry(lambda: s.post(url, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", PHASE="RUN", QUERY=query),
                              allow_redirects=False, timeout=120), "création du job")
    job = r.headers.get("Location")
    if r.status_code not in (200, 303) or not job:
        raise RuntimeError(f"TAP async {r.status_code}: {r.content[:300]!r}")
    try:
        t, ph = time.time(), ""
        while time.time() - t < timeout:
            ph = _retry(lambda: s.get(job + "/phase", timeout=60), "phase du job").text.strip()
            if ph in ("COMPLETED", "ERROR", "ABORTED"): break
            time.sleep(poll)
        if ph != "COMPLETED":
            err = _retry(lambda: s.get(job + "/error", timeout=60), "erreur du job").content[:300] if ph == "ERROR" else b""
            raise RuntimeError(f"TAP async : phase {ph or 'inconnue'} après {time.time() - t:.0f} s {err!r}")
        return _retry(lambda: s.get(job + "/results/result", timeout=600), "résultat du job").content
    finally:
        try: s.post(job, data=dict(ACTION="DELETE"), allow_redirects=False, timeout=60)
        except Exception: pass

def _sync(query, timeout=600):
    """Requête de données. v0.9.19 : passe par _async si WBT_TAP_ASYNC=1 ; même contrôle du contenu dans les deux cas.
    Les comptages (server_count, slice_count) restent synchrones."""
    if ASYNC:
        content = _async(query)
        if not content.startswith(b"source_id"): raise RuntimeError(f"TAP async : contenu inattendu {content[:300]!r}")
        return content
    r = _session().post(TAP_URL, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query), timeout=timeout)
    if r.status_code != 200 or not r.content.startswith(b"source_id"):
        raise RuntimeError(f"TAP {r.status_code}: {r.content[:300]!r}")
    return r.content

def columns(release):
    cols = list(CFG["columns_base"])
    if release == "dr4": cols += CFG["columns_dr4_extra"]
    return cols

def server_count(release):
    sch = CFG["tap"]["schema"][release]; t = CFG["tap"]
    q = (f"SELECT COUNT(*) AS n FROM {sch}.gaia_source WHERE parallax > {t['plx_min_catalog']} "
         f"AND parallax_over_error > {t['snr_catalog']}")
    r = _retry(lambda: _session().post(TAP_URL, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=300), "comptage")
    return int(r.text.strip().splitlines()[-1])

def slice_count(release, lo, hi):
    """v0.9.1 : nombre de lignes attendu par le serveur pour une tranche [lo, hi[ de parallaxe."""
    sch = CFG["tap"]["schema"][release]
    q = (f"SELECT COUNT(*) AS n FROM {sch}.gaia_source WHERE parallax >= {lo:.6f} AND parallax < {hi:.6f} "
         f"AND parallax_over_error > {CFG['tap']['snr_catalog']}")
    r = _retry(lambda: _session().post(TAP_URL, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=300), "comptage")
    return int(r.text.strip().splitlines()[-1])

def fetch_range(release, lo, hi, outdir, depth=0):
    out = os.path.join(outdir, f"{release}_{lo:.6f}_{hi:.6f}.csv")
    if os.path.exists(out) and os.path.getsize(out) > 100: return
    sch = CFG["tap"]["schema"][release]
    q = (f"SELECT {', '.join(columns(release))} FROM {sch}.gaia_source WHERE parallax >= {lo:.6f} AND parallax < {hi:.6f} "
         f"AND parallax_over_error > {CFG['tap']['snr_catalog']}")
    t = time.time(); content = _sync(q)
    n = content.count(b"\n") - 1
    if n >= CFG["tap"]["row_limit"]:                     # troncature silencieuse : on coupe en deux (volume égal)
        mid = 1000 / (((1000/lo)**3 + (1000/min(hi, 1e4))**3) / 2) ** (1/3)
        print(f"{'  '*depth}{lo:.3f}-{hi:.3f} : {n} lignes = limite, découpe en {lo:.3f}-{mid:.3f}-{hi:.3f}", flush=True)
        fetch_range(release, lo, mid, outdir, depth+1); fetch_range(release, mid, hi, outdir, depth+1); return
    ref = slice_count(release, lo, hi)                    # v0.9.1 : troncature silencieuse SOUS la limite de lignes
    if n != ref: raise RuntimeError(f"tranche {lo:.6f}-{hi:.6f} incomplète : {n} lignes reçues, {ref} attendues")
    open(out, "wb").write(content)
    print(f"{'  '*depth}{lo:.3f}-{hi:.3f} mas : {n} lignes, {time.time()-t:.0f} s", flush=True)

def fetch_catalog(release, outdir=".", n_slices=None):
    t = CFG["tap"]; dmax = 1000 / t["plx_min_catalog"]
    if TAP_URL != CFG["tap"]["url"]: print(f"serveur TAP de repli : {TAP_URL} (complétude vérifiée contre ce même serveur)", flush=True)
    n_slices = n_slices or int(np.ceil(1.3 * server_count(release) / t["row_limit"]))   # identique pour tous les terminaux
    edges = [dmax*(k/n_slices)**(1/3) for k in range(n_slices+1)]
    plx = [1e6] + [1000/d for d in edges[1:]]
    M, R = int(os.environ.get("M", "1")), int(os.environ.get("R", "0"))
    for k in range(n_slices):
        if k % M != R: continue
        for attempt in range(3):
            try: fetch_range(release, plx[k+1], plx[k], outdir); break
            except Exception as e: print("erreur", k, e, flush=True); time.sleep(10)

def check_complete(release, outdir="."):
    import glob
    ids = pd.concat([pd.read_csv(f, usecols=["source_id"]) for f in glob.glob(os.path.join(outdir, f"{release}_*.csv"))]).source_id
    n, nu, ref = len(ids), ids.nunique(), server_count(release)
    print(f"local {n} lignes, {nu} uniques / serveur {ref}")
    return nu == ref and n == nu

def fetch_extra(release, source_ids, table, cols, chunk=400):
    """Table annexe pour une liste de source_id (crible final, quelques milliers de sources)."""
    sch = CFG["tap"]["schema"][release]; parts = []
    ids = np.unique(np.asarray(source_ids, dtype=np.int64))
    for i in range(0, len(ids), chunk):
        lst = ",".join(map(str, ids[i:i+chunk]))
        q = f"SELECT source_id, {', '.join(cols)} FROM {sch}.{table} WHERE source_id IN ({lst})"
        from io import BytesIO
        parts.append(pd.read_csv(BytesIO(_sync(q))))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["source_id"]+cols)

def repair(release, outdir="."):
    """v0.9.1 : compare chaque tranche locale au compte du serveur et supprime les tranches incomplètes,
    qu'une nouvelle passe de fetch_catalog retéléchargera. Renvoie la liste des tranches supprimées."""
    import glob, re
    bad = []
    for f in sorted(glob.glob(os.path.join(outdir, f"{release}_*.csv"))):
        lo, hi = map(float, re.findall(rf"{release}_([\d.]+)_([\d.]+)\.csv", os.path.basename(f))[0])
        n = sum(1 for _ in open(f, "rb")) - 1; ref = slice_count(release, lo, hi)
        if n != ref: bad.append(f); print(f"incomplète : {os.path.basename(f)} ({n} lignes sur {ref}) — supprimée", flush=True); os.remove(f)
    print(f"{len(bad)} tranche(s) incomplète(s) supprimée(s)" + (" : relance « python run_wbt.py " + release + " fetch »." if bad else "."))
    return bad

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "repair": repair(sys.argv[2]); sys.exit()
    rel = sys.argv[1] if len(sys.argv) > 1 else CFG["release"]
    fetch_catalog(rel)
