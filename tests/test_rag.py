"""Tests du RAG sans appel au LLM : analyse des sorties, citations, garde-fou, prompts."""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "src" / "demo"))

from rag import rag  # noqa: E402

PASSAGES = [{"article": "14 bis", "fr": "Le préavis..."}, {"article": "14", "fr": "..."}]


def test_articles_dans_texte_fr_et_ar():
    assert rag.articles_dans_texte("Selon l'article 14 bis et l'Article 23.") == ["14 bis", "23"]
    assert rag.articles_dans_texte("حسب الفصل 14 مكرر") == ["14 bis"]


def test_normaliser_article():
    assert rag.normaliser_article("Article 14 BIS") == "14 bis"
    assert rag.normaliser_article(23) == "23"
    assert rag.normaliser_article("n'importe quoi") is None


def test_analyser_json_valide():
    brut = json.dumps({"reponse": "r", "articles_cites": ["article 14 bis"], "extrait": "e", "abstention": False})
    s = rag.analyser("P2", brut)
    assert s["articles_cites"] == ["14 bis"] and s["json_valide"] is True


def test_analyser_json_invalide_ne_plante_pas():
    s = rag.analyser("P2", "pas du json, article 5")
    assert s["json_valide"] is False and s["articles_cites"] == ["5"]


def test_verification_rejette_citation_non_fournie():
    s = rag.verifier_citations({"reponse": "x", "articles_cites": ["99"], "extrait": "", "abstention": False}, PASSAGES)
    assert s["abstention"] is True and s["rejet"].startswith("citation_non_fournie")


def test_verification_rejette_absence_de_citation():
    s = rag.verifier_citations({"reponse": "x", "articles_cites": [], "extrait": "", "abstention": False}, PASSAGES)
    assert s["abstention"] is True and s["rejet"] == "aucune_citation"


def test_verification_garde_citation_fournie():
    s = rag.verifier_citations({"reponse": "x", "articles_cites": ["14 bis"], "extrait": "", "abstention": False}, PASSAGES)
    assert s["abstention"] is False and s["rejet"] is None


def test_p0_ne_recoit_aucun_passage():
    m = rag.construire_messages("P0", "q", PASSAGES)
    assert all("Articles fournis" not in x["content"] for x in m)


def test_p3_contient_les_exemples():
    ex = [{"question": "qe", "passages": PASSAGES, "sortie": {"abstention": True}}]
    m = rag.construire_messages("P3", "q", PASSAGES, ex)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]


def test_normaliser_article_formats_arabes_et_ponctuation():
    from rag.rag import normaliser_article
    assert normaliser_article("الفصل 14") == "14"
    assert normaliser_article("الفصل 14 مكرر") == "14 bis"
    assert normaliser_article("فصل 23") == "23"
    assert normaliser_article("article 14 bis.") == "14 bis"
    assert normaliser_article("Art. 79") == "79"
    assert normaliser_article("الفصل الرابع عشر") is None  # nombre en toutes lettres : non reconnu


def test_message_abstention_selon_ecriture():
    from rag.rag import message_abstention, MESSAGE_ABSTENTION, MESSAGE_ABSTENTION_AR
    assert message_abstention("ما هي مدة فترة التجربة؟") == MESSAGE_ABSTENTION_AR
    assert message_abstention("Quelle est la période d'essai ?") == MESSAGE_ABSTENTION


class _IndexFactice:
    """Encodeur dense factice : renvoie un classement fixe (aucun modèle neuronal)."""
    def __init__(self, ordre):
        self.ordre = ordre

    def classer(self, question, langues=None):
        return [(lab, 1.0 - i / 100) for i, lab in enumerate(self.ordre)]


def test_hybride_option_bm25_pipeline():
    """Audit 05/12/2026 : l'option bm25="pipeline" fusionne le BM25 du pipeline (racinisation) ; défaut "brut".
    Question traduite du cas arabizi : le BM25 du pipeline classe l'article 12 premier, le brut 29e."""
    import repondre
    from rag import rag
    q = "هل يمكن للمؤجر محاسبة العامل في حال تسببه في كسر شيء عن طريق الخطأ؟"
    assert rag.classement_bm25_pipeline(q)[0] == "12"
    corpus = repondre.charger()
    index = _IndexFactice([])  # dense neutre : on isole la contribution du BM25
    assert rag.BM25_HYBRIDE == "brut"
    pipe = [p["article"] for p in rag.passages_hybrides(q, corpus, index, k=3, bm25="pipeline")]
    defaut = [p["article"] for p in rag.passages_hybrides(q, corpus, index, k=3)]
    assert "12" in pipe and "12" not in defaut


def test_hybride_refuse_un_bm25_inconnu():
    import pytest
    from rag import rag
    with pytest.raises(ValueError):
        rag.passages_hybrides("q", {}, _IndexFactice([]), bm25="autre")


def test_requete_fr_classe_par_e5_seul():
    """Audit du prétraitement (06/12/2026) : avec une traduction française, seul e5 sur cette traduction classe."""
    import repondre
    from rag import rag

    class Index:
        def classer(self, q, langues=None):
            return [("74", 0.9), ("6", 0.8), ("11", 0.7)] if q.startswith("Quelle") else [("999", 0.9)]
    corpus = repondre.charger()
    p = rag.passages_hybrides("ما هي فترة الراحة", corpus, Index(), k=3, requete_fr="Quelle est la durée de repos ?")
    assert [x["article"] for x in p] == ["74", "6", "11"]
    assert p[0].get("ar") and p[0].get("fr")  # article 74 désormais présent dans l'index arabe
