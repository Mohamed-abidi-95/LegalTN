import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from traduction import dialecte  # noqa: E402


def test_candidats():
    assert dialecte.est_candidat("قداش من ساعة نجم نخدم في الجمعة؟")
    assert dialecte.est_candidat("chhal men se3a nekhdem fel jem3a?")
    assert dialecte.est_candidat("mrati weldet 3andi 7a9 fi ra7a?")
    assert not dialecte.est_candidat("Quelle est la durée maximale du travail effectif par semaine ?")
    assert not dialecte.est_candidat("Un salarié a-t-il droit à un congé à l'occasion de la naissance ?")


def test_francais_jamais_envoye():
    def interdit(q, cle):
        raise AssertionError("ne doit pas appeler l'API")
    r = dialecte.traduire("Quelle est la période d'essai ?", appeler=interdit)
    assert r["source"] == "aucune" and r["question"] == "Quelle est la période d'essai ?"


def test_repli_si_erreur(monkeypatch, tmp_path):
    monkeypatch.setattr(dialecte, "CACHE", tmp_path / "c.json")
    monkeypatch.setattr(dialecte, "_cle_api", lambda: "x")
    def panne(q, cle):
        raise OSError("hors ligne")
    r = dialecte.traduire("chhal men se3a nekhdem?", appeler=panne)
    assert r["source"] == "repli" and r["question"] == "chhal men se3a nekhdem?"


def test_sortie_non_arabe_refusee(monkeypatch, tmp_path):
    monkeypatch.setattr(dialecte, "CACHE", tmp_path / "c.json")
    monkeypatch.setattr(dialecte, "_cle_api", lambda: "x")
    r = dialecte.traduire("chhal men se3a nekhdem?", appeler=lambda q, c: "Quelle est la capitale ?")
    assert r["source"] == "repli" and r["erreur"] == "sortie_non_arabe"


def test_traduction_mise_en_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(dialecte, "CACHE", tmp_path / "c.json")
    monkeypatch.setattr(dialecte, "_cle_api", lambda: "x")
    r = dialecte.traduire("قداش نخدم؟", appeler=lambda q, c: "كم ساعة أعمل؟")
    assert r["traduite"] and r["question"] == "كم ساعة أعمل؟"
    r2 = dialecte.traduire("قداش نخدم؟", appeler=lambda q, c: (_ for _ in ()).throw(AssertionError()))
    assert r2["source"] == "cache"


def test_arabizi_chiffres_en_toute_position():
    """Test arabizi du 06/12/2026 : « 3a9d » (chiffre initial puis chiffre interne) n'était pas reconnu."""
    from traduction import dialecte
    assert dialecte.est_candidat("Chnowa yaani 3a9d choghl ?")
    assert not dialecte.est_candidat("Article 14 bis : préavis de 30 jours pour 500 salariés ?")


def test_reponse_mal_formee_relancee_avec_prefixe(tmp_path, monkeypatch):
    from traduction import dialecte
    monkeypatch.setattr(dialecte, "CACHE", tmp_path / "cache.json")
    monkeypatch.setattr(dialecte, "_cle_api", lambda: "cle")
    appels = []

    def appeler(q, cle):
        appels.append(q)
        if not q.startswith("Question : "):
            raise KeyError("parts")
        return "ما هو القانون؟"
    r = dialecte.traduire("Chnowa el 9anoun ?", appeler=appeler)
    assert r["source"] == dialecte.MODELE and r["question"] == "ما هو القانون؟" and len(appels) == 2


def test_traduire_fr_cache_relance_et_garde_fous(tmp_path, monkeypatch):
    from traduction import dialecte
    monkeypatch.setattr(dialecte, "CACHE_FR", tmp_path / "fr.json")
    monkeypatch.setattr(dialecte, "_cle_api", lambda: "cle")
    assert dialecte.traduire_fr("Quel est le préavis ?") is None          # français : jamais envoyé
    appels = []

    def appeler(q, cle):
        appels.append(q)
        if not q.startswith("Question : "):
            raise KeyError("parts")
        return "Que signifie un contrat de travail ?"
    assert dialecte.traduire_fr("Chnowa yaani 3a9d choghl ?", appeler) == "Que signifie un contrat de travail ?"
    assert len(appels) == 2
    assert dialecte.traduire_fr("Chnowa yaani 3a9d choghl ?", lambda q, c: 1 / 0) == "Que signifie un contrat de travail ?"  # cache
    assert dialecte.traduire_fr("ما معنى عقد الشغل؟", lambda q, c: "ما معنى عقد الشغل؟") is None  # sortie encore arabe


def test_traduire_fr_sans_cle(monkeypatch, tmp_path):
    from traduction import dialecte
    monkeypatch.setattr(dialecte, "CACHE_FR", tmp_path / "fr.json")
    monkeypatch.setattr(dialecte, "_cle_api", lambda: None)
    assert dialecte.traduire_fr("ما معنى عقد الشغل؟") is None
