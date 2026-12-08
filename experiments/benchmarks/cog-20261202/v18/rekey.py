"""v18 C4 / perception P2 : identités individuelles sans collision. Défaut établi (C3, post-hoc) : la clé d'identité de v17/P1 est la case 4×4 du centre de la boîte englobante ; un objet et son cadre d'effet
(effet « frame ») partagent la même clé, donc l'apparition du cadre était invisible dans le dictionnaire clé→attributs (l'ouverture d'une porte n'était pas une « réponse » : étiquette y = 0).
P2 : clé = (case, largeur, hauteur de la boîte englobante). Aucune sémantique de jeu ; mêmes trames, mêmes événements."""
import sys, os, copy
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2lib
def _rk(ents): return [dict(x, key=(x["key"][0], x["key"][1], x["w"], x["h"])) for x in ents]
def rekey_event(ev):
    p = ev["P1"]; before = p["before"]; X = c2lib.inside(before, ev["truth"]["p"]); ck = (X["key"][0], X["key"][1], X["w"], X["h"]) if X is not None else (p["click"][0], p["click"][1], 0, 0)
    q = dict(p, before=_rk(before), after=_rk(p["after"]), click=ck); return q
def to_P2(events): return [dict(ev, P2=rekey_event(ev)) for ev in events]

def _sig(x): return (x["col"], x["shp"], x["n"], x["w"], x["h"])
def local_response(ev):
    """Réponse locale (instrument de mesure et variable apprise de C4) : changement au site du clic = l'ensemble des entités dont la case 4×4 du centre est celle de l'entité cliquée diffère avant/après
    (changement, disparition ou apparition d'une entité dans cette case, p. ex. un cadre d'effet). Générique, sans catégorie de mécanisme. Retourne (L, A, V, C, niveau) :
    L ∈ {0 aucun changement, 1 changement local} ; A/V/C : apparition/disparition/changement d'entités HORS de cette case (identité = clé P2)."""
    if ev["levelup"]: return (2, 0, 0, 0, 1)
    cell = tuple(ev["click"][:2]); b = ev["before"]; a = ev["after"]
    lb = sorted(_sig(x) for x in b if tuple(x["key"][:2]) == cell); la = sorted(_sig(x) for x in a if tuple(x["key"][:2]) == cell)
    L = 0 if lb == la else 1      # v18 C4 : changement local binaire (effets visuels variables selon l'épisode : disparition, recoloration, cadre)
    bo = {x["key"]: _sig(x) for x in b if tuple(x["key"][:2]) != cell}; ao = {x["key"]: _sig(x) for x in a if tuple(x["key"][:2]) != cell}
    return (L, int(any(k not in bo for k in ao)), int(any(k not in ao for k in bo)), int(any(k in ao and ao[k] != bo[k] for k in bo)), 0)
def y_local(events): return [int(local_response(e)[0] != 0 or e["levelup"]) for e in events]
