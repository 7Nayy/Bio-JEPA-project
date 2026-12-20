"""
results_io.py

Schéma canonique unique pour les fichiers JSON de ``results/``.

Contexte
────────
Les résultats few-shot ont été produits par plusieurs scripts et plusieurs
notebooks successifs, chacun avec sa propre mise en forme. Trois formats
cohabitent aujourd'hui dans ``results/`` :

  v1a  {"N_values": [...], "bio_jepa": [{"mean_r":…, "std_r":…}, …]}
  v1b  {"N_values": [...], "bio_jepa": [{"N":…, "pearson_r":{"mean","std"}}, …]}
  v1c  {"graphmae_fewshot": {"10": {"mean":…, "std":…}, …}}

``app.py`` contournait le problème avec un renifleur de format, et trois
fichiers lèvent une ``KeyError`` si on les lit avec le schéma le plus récent.
Ce module définit un schéma unique (v2), écrit tous les nouveaux résultats
dedans, et migre les anciens à la lecture.

Schéma v2
─────────
::

    {
      "schema_version": 2,
      "target":     "CHEMBL251" | null,
      "target_nom": "Récepteur A2A (adénosine)" | null,
      "N_values":   [10, 50, …],
      "n_runs":     5,
      "methods": {
        "<nom_methode>": [
          {"N": 10,
           "pearson_r":  {"mean": …, "std": …},
           "spearman_r": {"mean": …, "std": …} | null,
           "rmse":       {"mean": …, "std": …} | null,
           "mae":        {"mean": …, "std": …} | null},
          …
        ]
      },
      "config":     { … hyperparamètres du run … },
      "provenance": { … voir construire_provenance() … }
    }

Les clés historiques de premier niveau (``bio_jepa``, ``gnn_supervise``, …)
sont conservées en alias vers les mêmes listes, pour que les notebooks Colab
existants continuent de fonctionner. Elles sont dépréciées : tout nouveau
code doit passer par ``charger_resultats()`` / ``extraire_courbe()``.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = 2

#: Métriques portées par chaque point de courbe. Seule ``pearson_r`` est
#: obligatoire ; les autres valent ``None`` quand le run ne les a pas produites
#: (cas des fichiers hérités, qui ne stockaient que le r de Pearson).
METRIQUES = ('pearson_r', 'spearman_r', 'rmse', 'mae')

#: Champs facultatifs à côté de 'mean' et 'std' dans une métrique : bornes de
#: l'intervalle de confiance à 95 % et nombre de mesures agrégées.
CHAMPS_IC = ('ci95_low', 'ci95_high', 'n')

#: Clés de premier niveau écrites en alias pour compatibilité ascendante.
ALIAS_COMPAT = ('bio_jepa', 'gnn_supervise')


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def _git_commit(repo_dir: str | None = None) -> str | None:
    """SHA court du HEAD, ou None hors dépôt git."""
    try:
        out = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _git_propre(repo_dir: str | None = None) -> bool | None:
    """True si l'arbre de travail est propre, None si indéterminable."""
    try:
        out = subprocess.run(
            ['git', 'status', '--porcelain'],
            cwd=repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() == ''


def _versions() -> dict[str, str]:
    v = {'python': platform.python_version()}
    for nom, module in (('torch', 'torch'), ('numpy', 'numpy'),
                        ('rdkit', 'rdkit'), ('sklearn', 'sklearn')):
        try:
            v[nom] = __import__(module).__version__
        except Exception:
            pass
    return v


def construire_provenance(script: str | None = None, **extra: Any) -> dict:
    """
    Métadonnées permettant de rejouer un résultat (objectif O1 du mémoire).

    Args:
        script : Nom du script générateur. Par défaut ``sys.argv[0]``.
        extra  : Champs additionnels à fusionner (ex. ``note=…``).

    Returns:
        Dictionnaire de provenance.
    """
    prov = {
        'schema_version': SCHEMA_VERSION,
        'genere_le'     : datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'script'        : script or os.path.basename(sys.argv[0]) or None,
        'git_commit'    : _git_commit(),
        'git_propre'    : _git_propre(),
        'versions'      : _versions(),
    }
    prov.update(extra)
    return prov


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def point_courbe(N: int, **metriques: dict | None) -> dict:
    """
    Un point de courbe au schéma v2.

    Args:
        N          : Nombre d'exemples étiquetés.
        metriques  : Pour chaque nom de METRIQUES, un dict {'mean','std'} ou None.

    Returns:
        Le point, avec toutes les clés de METRIQUES présentes.

    Raises:
        ValueError: Si une métrique inconnue est passée, ou si ``pearson_r``
            manque, ou si un dict de métrique n'a pas 'mean' et 'std'.
    """
    inconnues = set(metriques) - set(METRIQUES)
    if inconnues:
        raise ValueError(f"Métriques inconnues : {sorted(inconnues)}")
    if metriques.get('pearson_r') is None:
        raise ValueError("'pearson_r' est obligatoire dans un point de courbe")

    point: dict[str, Any] = {'N': int(N)}
    for nom in METRIQUES:
        val = metriques.get(nom)
        if val is not None:
            if not isinstance(val, dict) or 'mean' not in val or 'std' not in val:
                raise ValueError(
                    f"La métrique '{nom}' doit être un dict avec 'mean' et 'std'"
                )
            retenu = {'mean': float(val['mean']), 'std': float(val['std'])}
            # Champs facultatifs d'intervalle de confiance (objectif O2).
            for extra in CHAMPS_IC:
                if val.get(extra) is not None:
                    retenu[extra] = (int(val[extra]) if extra == 'n'
                                     else float(val[extra]))
            val = retenu
        point[nom] = val
    return point


def agreger_avec_ic(valeurs, niveau: float = 0.95) -> dict:
    """
    Moyenne, écart-type et intervalle de confiance de Student sur n mesures.

    Les n mesures sont les graines de split : l'intervalle décrit donc la
    variabilité due au découpage, ce que demande l'objectif O2. Avec moins
    de deux mesures, l'intervalle est indéfini et seuls 'mean', 'std' et 'n'
    sont renvoyés.

    Args:
        valeurs : Les mesures (une par graine).
        niveau  : Niveau de confiance, 0.95 par défaut.

    Returns:
        {'mean', 'std', 'n'} et, dès deux mesures, 'ci95_low' / 'ci95_high'.
        ``std`` est l'écart-type d'échantillon (ddof=1) dès deux mesures,
        pour rester cohérent avec l'intervalle.

    Raises:
        ValueError: Si ``valeurs`` est vide.
    """
    import numpy as np

    v = np.asarray(list(valeurs), dtype=np.float64)
    if v.size == 0:
        raise ValueError('Aucune valeur à agréger')

    moyenne = float(v.mean())
    if v.size == 1:
        return {'mean': moyenne, 'std': 0.0, 'n': 1}

    ecart = float(v.std(ddof=1))
    from scipy import stats as _stats
    marge = float(_stats.t.ppf(0.5 + niveau / 2, v.size - 1)
                  * ecart / np.sqrt(v.size))
    return {
        'mean'     : moyenne,
        'std'      : ecart,
        'n'        : int(v.size),
        'ci95_low' : moyenne - marge,
        'ci95_high': moyenne + marge,
    }


def construire_resultats(
    *,
    methods: dict[str, list[dict]],
    target: str | None = None,
    target_nom: str | None = None,
    n_runs: int | None = None,
    config: dict | None = None,
    provenance: dict | None = None,
    N_values: list[int] | None = None,
) -> dict:
    """
    Assemble un document v2 complet.

    Args:
        methods    : {nom_methode: [point_courbe(...), …]}. Chaque liste doit
                     être triée par N croissant.
        target     : ID ChEMBL de la cible, ou None si non applicable.
        target_nom : Nom lisible de la cible.
        n_runs     : Nombre de répétitions par N.
        config     : Hyperparamètres du run.
        provenance : Provenance ; construite automatiquement si omise.
        N_values   : Grille de N ; déduite des méthodes si omise.

    Returns:
        Le document v2, prêt à être sérialisé.

    Raises:
        ValueError: Si ``methods`` est vide ou si les méthodes n'ont pas la
            même grille de N.
    """
    if not methods:
        raise ValueError("Au moins une méthode est requise")

    grilles = {nom: [p['N'] for p in pts] for nom, pts in methods.items()}
    reference = N_values if N_values is not None else next(iter(grilles.values()))
    for nom, grille in grilles.items():
        if grille != list(reference):
            raise ValueError(
                f"La méthode '{nom}' a la grille N {grille}, "
                f"attendu {list(reference)}"
            )

    doc: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'target'        : target,
        'target_nom'    : target_nom,
        'N_values'      : list(reference),
        'n_runs'        : n_runs,
        'methods'       : methods,
        'config'        : config or {},
        'provenance'    : provenance or construire_provenance(),
    }
    # Alias dépréciés, pour les notebooks existants.
    for cle in ALIAS_COMPAT:
        if cle in methods:
            doc[cle] = methods[cle]
    return doc


def sauver_resultats(chemin: str, doc: dict) -> None:
    """Écrit un document v2 (création du dossier parent si besoin)."""
    if doc.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(
            f"Document en schéma {doc.get('schema_version')!r}, "
            f"attendu {SCHEMA_VERSION}"
        )
    os.makedirs(os.path.dirname(chemin) or '.', exist_ok=True)
    with open(chemin, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write('\n')


# ---------------------------------------------------------------------------
# Lecture et migration
# ---------------------------------------------------------------------------

def _bloc_vers_points(bloc: Any, N_values: list[int] | None) -> list[dict]:
    """
    Convertit un bloc de méthode hérité en liste de points v2.

    Trois formes acceptées :
      * dict  {"10": {"mean","std"}, …}                      (v1c)
      * liste [{"N", "pearson_r": {...}, …}, …]              (v1b)
      * liste [{"mean_r","std_r"}, …] alignée sur N_values   (v1a)
    """
    if isinstance(bloc, dict):
        Ns = sorted(int(n) for n in bloc)
        return [
            point_courbe(
                n,
                pearson_r={'mean': bloc[str(n)]['mean'], 'std': bloc[str(n)]['std']},
            )
            for n in Ns
        ]

    if not isinstance(bloc, list) or not bloc:
        raise ValueError(f"Bloc de méthode illisible : {type(bloc).__name__}")

    premier = bloc[0]
    if 'pearson_r' in premier:
        return [
            point_courbe(
                p['N'],
                pearson_r=p['pearson_r'],
                spearman_r=p.get('spearman_r'),
                rmse=p.get('rmse'),
                mae=p.get('mae'),
            )
            for p in bloc
        ]

    if 'mean_r' in premier:
        if N_values is None or len(N_values) != len(bloc):
            raise ValueError(
                "Format {'mean_r','std_r'} sans 'N_values' de même longueur"
            )
        return [
            point_courbe(n, pearson_r={'mean': p['mean_r'], 'std': p['std_r']})
            for n, p in zip(N_values, bloc)
        ]

    raise ValueError(f"Clés de point inconnues : {sorted(premier)}")


#: Clés de méthode génériques écrites par certains scripts hérités. Quand le
#: document porte un champ ``baseline``, la clé est renommée d'après lui.
CLES_GENERIQUES = ('results', 'resultats')


def _slug(nom: str) -> str:
    """'AttrMasking' → 'attrmasking' ; 'GNN supervisé' → 'gnn_supervise'."""
    import re
    import unicodedata
    sans_accent = ''.join(
        c for c in unicodedata.normalize('NFKD', nom)
        if not unicodedata.combining(c)
    )
    return re.sub(r'[^a-z0-9]+', '_', sans_accent.lower()).strip('_')


def _normaliser_cible(brut: str | None) -> tuple[str | None, str | None]:
    """
    Sépare un champ ``target`` hérité en (id_chembl, nom_lisible).

    'A2A (ChEMBL251)' → ('CHEMBL251', 'A2A (ChEMBL251)')
    'CHEMBL251'       → ('CHEMBL251', None)
    None              → (None, None)
    """
    if not brut:
        return None, None
    import re
    m = re.search(r'CHEMBL\d+', brut, flags=re.IGNORECASE)
    if not m:
        return None, brut
    ident = m.group(0).upper()
    return ident, (None if brut.strip().upper() == ident else brut)


def migrer_vers_v2(doc: dict, origine: str | None = None) -> dict:
    """
    Migre un document hérité vers le schéma v2, sans inventer de donnée.

    Les métriques absentes des fichiers d'origine (Spearman, RMSE) restent à
    ``None`` — elles n'ont jamais été enregistrées et ne sont pas
    reconstructibles. ``target`` reste ``None`` quand le fichier ne le porte
    pas : les noms de fichiers ne sont pas une source fiable.

    Args:
        doc     : Document chargé depuis le disque.
        origine : Chemin du fichier, pour la trace de provenance.

    Returns:
        Un document v2 équivalent.
    """
    if doc.get('schema_version') == SCHEMA_VERSION:
        return doc

    N_values = doc.get('N_values')
    reserve = {
        'schema_version', 'target', 'target_nom', 'N_values', 'n_runs',
        'methods', 'config', 'provenance', 'protocol', 'baseline',
        'reference', 'pretrain',
    }
    methods: dict[str, list[dict]] = {}
    for cle, bloc in doc.items():
        if cle in reserve or not isinstance(bloc, (list, dict)):
            continue
        try:
            points = _bloc_vers_points(bloc, N_values)
        except (ValueError, KeyError, TypeError):
            continue  # bloc qui n'est pas une courbe (métadonnées, etc.)
        nom = cle
        if cle in CLES_GENERIQUES and doc.get('baseline'):
            nom = _slug(str(doc['baseline']))
        methods[nom] = points

    if not methods:
        raise ValueError(
            f"Aucune courbe reconnaissable dans {origine or 'le document'}"
        )

    grille = N_values or [p['N'] for p in next(iter(methods.values()))]
    config = dict(doc.get('config') or {})
    for cle in ('protocol', 'baseline', 'reference', 'pretrain'):
        if cle in doc:
            config.setdefault(cle, doc[cle])

    provenance = construire_provenance(
        script='evaluation/results_io.migrer_vers_v2',
        migre_depuis_schema=1,
        fichier_origine=origine,
        note=(
            "Fichier hérité migré automatiquement. Les métriques Spearman et "
            "RMSE valent null : elles n'ont jamais été enregistrées par le "
            "script d'origine. La date et le commit ci-dessus sont ceux de la "
            "migration, pas du run."
        ),
    )

    cible, cible_nom = _normaliser_cible(doc.get('target'))
    n_runs = doc.get('n_runs')
    # Certains scripts rangeaient ces métadonnées dans un sous-dict 'protocol'.
    for sous in (doc.get('protocol'), config):
        if not isinstance(sous, dict):
            continue
        if cible is None:
            for champ in ('target', 'eval_dataset', 'dataset', 'cible'):
                cible, nom_deduit = _normaliser_cible(sous.get(champ))
                if cible is not None:
                    cible_nom = cible_nom or nom_deduit
                    break
        if n_runs is None:
            n_runs = sous.get('n_runs')

    return construire_resultats(
        methods=methods,
        target=cible,
        target_nom=doc.get('target_nom') or cible_nom,
        n_runs=n_runs,
        config=config,
        provenance=provenance,
        N_values=grille,
    )


def charger_resultats(chemin: str) -> dict:
    """
    Charge un fichier de ``results/`` et renvoie toujours un document v2.

    Les fichiers hérités sont migrés en mémoire ; le disque n'est pas modifié
    (voir ``scripts/migrer_resultats.py`` pour une migration sur disque).
    """
    with open(chemin, encoding='utf-8') as f:
        doc = json.load(f)
    return migrer_vers_v2(doc, origine=chemin)


def extraire_courbe(
    doc_ou_chemin: dict | str,
    methode: str,
    metrique: str = 'pearson_r',
) -> tuple[list[int], list[float], list[float]]:
    """
    Extrait (N_values, moyennes, écarts-types) d'une méthode d'un document.

    Args:
        doc_ou_chemin : Document v2 déjà chargé, ou chemin de fichier.
        methode       : Nom de la méthode (clé de ``methods``).
        metrique      : L'une de METRIQUES.

    Returns:
        (N, means, stds).

    Raises:
        KeyError  : Méthode absente du document.
        ValueError: Métrique inconnue, ou non enregistrée pour cette méthode.
    """
    if metrique not in METRIQUES:
        raise ValueError(f"Métrique inconnue : {metrique!r} (parmi {METRIQUES})")

    doc = (charger_resultats(doc_ou_chemin)
           if isinstance(doc_ou_chemin, str) else doc_ou_chemin)
    methods = doc.get('methods', {})
    if methode not in methods:
        raise KeyError(
            f"Méthode {methode!r} absente ; disponibles : {sorted(methods)}"
        )

    points = methods[methode]
    if any(p.get(metrique) is None for p in points):
        raise ValueError(
            f"La métrique '{metrique}' n'est pas enregistrée pour '{methode}' "
            f"dans ce fichier (run antérieur à son ajout)."
        )
    return (
        [p['N'] for p in points],
        [p[metrique]['mean'] for p in points],
        [p[metrique]['std'] for p in points],
    )
