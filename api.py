"""Adaptateur HTTP local ajouté à la reprise, autour de la démo BM25 récupérée.

Lancer : python -X utf8 api.py --port 8000
GET /health ; POST /repondre avec {"question": "...", "k": 3, "mode": "bm25" | "rag"}.
Le mode "rag" (Silver) interroge un LLM local via Ollama ; repli automatique sur BM25 s'il est absent.
Ne lance aucune évaluation et ne modifie ni seuil ni fichiers.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import sys

from src.demo import repondre
from src.pipeline import traitement

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rag import rag  # noqa: E402  (bibliothèque standard seulement : l'API reste sans dépendance)
from traduction import dialecte  # noqa: E402  (traduction du dialecte par Gemini, repli local)


MAX_OCTETS = 16384
MAX_CARACTERES = 2000
STATIC = (Path(__file__).resolve().parent / "static").resolve()
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml", ".webp": "image/webp", ".ico": "image/x-icon",
}


# "bm25" = pipeline de traitement des questions (mode historique, par défaut) ; "rag" = Silver.
MODES = ("bm25", "rag")
_CORPUS_RAG = {}


def corpus_rag():
    """Corpus BM25 utilisé par le RAG (celui des mesures Silver), chargé au premier appel seulement."""
    if not _CORPUS_RAG:
        _CORPUS_RAG.update(repondre.charger())
    return _CORPUS_RAG


_INDEX = {}


def index_dense():
    """Encodeur e5 pour les passages hybrides du RAG (choix Gold du 30/11/2026), chargé une fois.
    Bibliothèque absente ou erreur : None, et le RAG revient aux passages BM25 (mode Silver)."""
    if "index" not in _INDEX:
        try:
            from retrieval.dense import IndexDense, MODELE_DEFAUT
            _INDEX["index"] = IndexDense(corpus_rag(), MODELE_DEFAUT)
        except Exception as e:  # noqa: BLE001  (démo : ne jamais planter)
            print("Passages hybrides indisponibles, repli BM25 :", type(e).__name__, flush=True)
            _INDEX["index"] = None
    return _INDEX["index"]


# Pourquoi le système ne répond pas (audit du 05/12/2026) : « hors_perimetre » quand le BM25 du pipeline
# reste sous le seuil d'abstention (règle du mode classique, réglée sur le dev) ; « article_non_trouve »
# quand ce seuil est franchi mais que le RAG n'a pas trouvé ou pas pu citer un article. On ne dit plus
# « hors du Code du travail » pour une question qui en relève.
MESSAGES_ABSTENTION = {
    "hors_perimetre": repondre.MESSAGE_ABSTENTION,
    "article_non_trouve": ("La question semble relever du Code du travail, mais aucun des articles retrouvés ne "
                           "permet d'y répondre de manière fiable. Essayez de la reformuler ou d'être plus précis."),
}


def type_abstention(resultat, question, chaine):
    if resultat.get("mode") != "rag":
        return "hors_perimetre"  # mode classique : l'abstention vient du seuil BM25
    return "hors_perimetre" if chaine.repondre(question, k=1)["abstention"] else "article_non_trouve"


# Option « qualité max » du RAG (meilleure configuration mesurée, experiments.md 30/11/2026 : Gold 31/37
# contre 16/37, chiffre optimiste car choisi sur ce même jeu) : 3 reformulations Gemini fusionnées à la
# recherche, reclasseur bge-reranker-v2-m3 (top 20 -> 5), générateur Gemini. Dépend d'une API externe :
# seules la question et des articles publics du Code sont envoyés. Sans clé : repli sur le RAG standard.
MODELE_QUALITE = "gemini-3.1-flash-lite"
RECLASSEUR_QUALITE = "BAAI/bge-reranker-v2-m3"
K_QUALITE = 5
_RECLASSEUR = {}


def reclasseur():
    """Cross-encoder chargé une fois ; None si indisponible (le RAG garde alors l'ordre de la fusion)."""
    if "r" not in _RECLASSEUR:
        try:
            import torch
            from sentence_transformers import CrossEncoder
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            _RECLASSEUR["r"] = CrossEncoder(RECLASSEUR_QUALITE, device=dev, max_length=512,
                                            model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else {})
        except Exception as e:  # noqa: BLE001  (démo : ne jamais planter)
            print("Reclasseur indisponible :", type(e).__name__, flush=True)
            _RECLASSEUR["r"] = None
    return _RECLASSEUR["r"]


# Générateur du RAG standard au choix : « qwen » (local, défaut) ou « gemini » (en ligne ; mêmes passages).
MODELES_GENERATEUR = {"qwen": rag.MODELE_DEFAUT, "gemini": MODELE_QUALITE}


def repondre_rag(question, chaine, k, qualite="standard", question_origine=None, generateur="gemini"):
    """Mode RAG (variante P2V) : LLM limité aux articles retrouvés, citations vérifiées.

    Si le LLM est injoignable, on répond avec le pipeline et on le signale : la démo ne plante pas."""
    corpus = corpus_rag()
    langue = repondre.detecter_langue(question)
    index = index_dense()
    options = {}
    qmax = qualite == "max" and index is not None and bool(dialecte._cle_api())
    if qmax:
        options = {"modele": MODELE_QUALITE, "k_hybride": K_QUALITE, "reclasseur": reclasseur(),
                   "requetes_sup": dialecte.reformuler(question_origine or question)}
    requete_fr = None
    if not qmax and index is not None:  # RAG standard : arabe / tunisien / arabizi -> e5 sur la traduction FR
        requete_fr = dialecte.traduire_fr(question_origine or question)
    if not qmax and generateur == "gemini" and dialecte._cle_api():  # sans clé : qwen
        options = {"modele": MODELES_GENERATEUR["gemini"]}
    r = rag.repondre_rag(question, corpus, "P2V", index=index, pipeline=chaine, requete_fr=requete_fr, **options)
    if r.get("erreur"):
        repli = chaine.repondre(question, k=k)
        repli.update({"mode": "bm25", "avertissement":
                      "Modèle de langage indisponible : réponse par la recherche classique seule."})
        return repli
    textes = {}
    for lg in ("fr", "ar"):
        for a in corpus[lg].articles:
            if a["article"] in r["articles_cites"]:
                textes.setdefault(a["article"], {"article": a["article"], "page": a["page"]})
                textes[a["article"]].setdefault("texte_" + lg, a["texte"])
    return {
        "mode": "rag", "qualite": "max" if qmax else "standard",
        "passages_recherche": ("reformulations + hybride + reclasseur top 5" if qmax else
                               "e5 sur la traduction française, top 3" if requete_fr else
                               "hybride top 3" if index is not None else "bm25 top 3"),
        "traduction_fr": requete_fr,
        "modele": r["modele"], "langue": langue, "abstention": r["abstention"],
        "reponse": r["reponse"], "extrait": r["extrait"],
        "articles_cites": [textes[a] for a in r["articles_cites"] if a in textes],
        "passages_fournis": r["passages"], "rejet": r.get("rejet"), "candidats": [],
    }


def creer_serveur(port=8000):
    chaine = traitement.pipeline()

    class Requetes(BaseHTTPRequestHandler):
        def envoyer(self, statut, contenu):
            corps = json.dumps(contenu, ensure_ascii=False).encode("utf-8")
            self.send_response(statut)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def servir_fichier(self, chemin):
            """Sert static/index.html sur / et les assets sous /static/.

            Refuse tout chemin sortant du dossier static."""
            if chemin == "/":
                fichier = STATIC / "index.html"
            elif chemin.startswith("/static/"):
                fichier = (STATIC / chemin[len("/static/"):]).resolve()
                if not fichier.is_relative_to(STATIC):
                    self.envoyer(404, {"erreur": "Route inconnue."})
                    return
            else:
                self.envoyer(404, {"erreur": "Route inconnue."})
                return
            if not fichier.is_file() or fichier.suffix not in MIME:
                self.envoyer(404, {"erreur": "Route inconnue."})
                return
            corps = fichier.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", MIME[fichier.suffix])
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):
            chemin = urlsplit(self.path).path
            if chemin != "/health":
                self.servir_fichier(chemin)
                return
            self.envoyer(200, {
                "statut": "ok",
                "articles_indexes": {langue: len(i["articles"]) for langue, i in chaine.index.items()},
            })

        def rejeter(self, statut, message):
            """Refus avant lecture du corps : on lit (et jette) le corps annoncé, dans une
            limite raisonnable, puis on ferme. Sinon, sous Windows, fermer une connexion qui
            contient encore des octets non lus provoque une réinitialisation TCP : le client
            reçoit ConnectionResetError/AbortedError au lieu du code d'erreur."""
            try:
                taille = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                taille = 0
            if 0 < taille <= 64 * MAX_OCTETS:
                self.rfile.read(taille)
            self.close_connection = True
            self.envoyer(statut, {"erreur": message})

        def do_POST(self):
            if urlsplit(self.path).path != "/repondre":
                self.rejeter(404, "Route inconnue.")
                return
            if self.headers.get_content_type() != "application/json":
                self.rejeter(415, "Envoyer un corps JSON.")
                return
            longueurs = self.headers.get_all("Content-Length", [])
            if len(longueurs) != 1 or self.headers.get("Transfer-Encoding"):
                self.rejeter(400, "Une longueur de requête explicite est nécessaire.")
                return
            try:
                taille = int(longueurs[0])
            except ValueError:
                taille = -1
            if taille < 0:
                self.rejeter(400, "Longueur de requête invalide.")
                return
            if taille > MAX_OCTETS:
                self.rejeter(413, "Requête trop longue.")
                return
            try:
                contenu = json.loads(self.rfile.read(taille).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                self.envoyer(400, {"erreur": "JSON UTF-8 invalide."})
                return
            if not isinstance(contenu, dict):
                self.envoyer(400, {"erreur": "Le corps doit être un objet JSON."})
                return
            question, k = contenu.get("question"), contenu.get("k", 3)
            if not isinstance(question, str) or not question.strip():
                self.envoyer(400, {"erreur": "Fournir une question non vide."})
                return
            if len(question) > MAX_CARACTERES:
                self.envoyer(400, {"erreur": f"Question limitée à {MAX_CARACTERES} caractères."})
                return
            if type(k) is not int or not 1 <= k <= 5:
                self.envoyer(400, {"erreur": "k doit être un entier entre 1 et 5."})
                return
            mode = contenu.get("mode", "bm25")
            if mode not in MODES:
                self.envoyer(400, {"erreur": f"mode doit être l'un de : {', '.join(MODES)}."})
                return
            traduire = contenu.get("traduire_dialecte", True)
            if not isinstance(traduire, bool):
                self.envoyer(400, {"erreur": "traduire_dialecte doit être un booléen."})
                return
            qualite = contenu.get("qualite", "standard")
            if qualite not in ("standard", "max"):
                self.envoyer(400, {"erreur": "qualite doit valoir 'standard' ou 'max'."})
                return
            # Défaut Gemini (choix de l'équipe, 06/12/2026 : 52/75 contre 43/75 pour qwen, p = 0,022) ; sans clé : qwen.
            generateur = contenu.get("generateur", "gemini")
            if generateur not in MODELES_GENERATEUR:
                self.envoyer(400, {"erreur": "generateur doit valoir 'qwen' ou 'gemini'."})
                return
            debut = time.perf_counter()
            trad = dialecte.traduire(question) if traduire else None
            q = trad["question"] if trad else question.strip()
            if mode == "rag":
                resultat = repondre_rag(q, chaine, k, qualite, question.strip(), generateur)
            else:
                resultat = chaine.repondre(q, k=k)
                resultat["mode"] = "bm25"
            if trad and trad["source"] != "aucune":
                resultat["traduction"] = {k2: trad[k2] for k2 in ("origine", "question", "traduite", "source", "erreur")}
            if resultat["abstention"]:
                resultat["type_abstention"] = type_abstention(resultat, q, chaine)
                resultat["message"] = MESSAGES_ABSTENTION[resultat["type_abstention"]]
            resultat["latence_ms"] = round((time.perf_counter() - debut) * 1000, 3)
            self.envoyer(200, resultat)

    return ThreadingHTTPServer(("127.0.0.1", port), Requetes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serveur = creer_serveur(args.port)
    print(f"API LegalTN : http://127.0.0.1:{serveur.server_port}/health", flush=True)
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        serveur.server_close()


if __name__ == "__main__":
    main()
