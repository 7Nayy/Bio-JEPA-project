"""
Tests du schéma canonique des résultats (``evaluation/results_io.py``).

    python -m pytest tests/test_results_io.py -q
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.results_io import (  # noqa: E402
    SCHEMA_VERSION,
    charger_resultats,
    construire_resultats,
    extraire_courbe,
    migrer_vers_v2,
    point_courbe,
    sauver_resultats,
)

N_GRILLE = [10, 50, 100]


def _points(valeurs, avec_extras=True):
    return [
        point_courbe(
            N,
            pearson_r={'mean': v, 'std': 0.01},
            spearman_r={'mean': v - 0.01, 'std': 0.01} if avec_extras else None,
            rmse={'mean': 1.0, 'std': 0.1} if avec_extras else None,
        )
        for N, v in zip(N_GRILLE, valeurs)
    ]


# ── Construction ───────────────────────────────────────────────────────────

def test_point_courbe_exige_pearson():
    with pytest.raises(ValueError, match='pearson_r'):
        point_courbe(10, rmse={'mean': 1.0, 'std': 0.1})


def test_point_courbe_rejette_metrique_inconnue():
    with pytest.raises(ValueError, match='inconnues'):
        point_courbe(10, pearson_r={'mean': .1, 'std': .0}, r2={'mean': 1, 'std': 0})


def test_point_courbe_rejette_metrique_sans_std():
    with pytest.raises(ValueError, match="'mean' et 'std'"):
        point_courbe(10, pearson_r={'mean': 0.1})


def test_point_courbe_complete_les_metriques_absentes():
    p = point_courbe(10, pearson_r={'mean': .1, 'std': .0})
    assert p == {'N': 10, 'pearson_r': {'mean': .1, 'std': .0},
                 'spearman_r': None, 'rmse': None, 'mae': None}


def test_construire_refuse_grilles_N_incoherentes():
    with pytest.raises(ValueError, match='grille'):
        construire_resultats(methods={
            'a': _points([.1, .2, .3]),
            'b': _points([.1, .2, .3])[:2],
        })


def test_alias_de_compatibilite_presents():
    doc = construire_resultats(methods={'bio_jepa': _points([.1, .2, .3])})
    assert doc['bio_jepa'] == doc['methods']['bio_jepa']


def test_sauver_refuse_un_document_non_v2(tmp_path):
    with pytest.raises(ValueError, match='schéma'):
        sauver_resultats(str(tmp_path / 'x.json'), {'schema_version': 1})


# ── Migration des formats hérités ──────────────────────────────────────────

def test_migration_format_mean_r(tmp_path):
    """v1a : [{'mean_r','std_r'}, …] aligné sur N_values."""
    legacy = {
        'N_values': N_GRILLE,
        'n_runs': 5,
        'bio_jepa': [{'mean_r': v, 'std_r': 0.02} for v in (.1, .2, .3)],
        'config': {'seed': 42},
    }
    v2 = migrer_vers_v2(legacy, origine='legacy.json')
    assert v2['schema_version'] == SCHEMA_VERSION
    N, mu, sd = extraire_courbe(v2, 'bio_jepa')
    assert (N, mu, sd) == (N_GRILLE, [.1, .2, .3], [.02, .02, .02])
    # Rien n'est inventé : les métriques jamais enregistrées restent nulles.
    assert all(p['rmse'] is None for p in v2['methods']['bio_jepa'])
    assert v2['provenance']['migre_depuis_schema'] == 1


def test_migration_format_dict_par_N():
    """v1c : {'10': {'mean','std'}, …}."""
    legacy = {'graphmae_fewshot': {str(N): {'mean': .1 * i, 'std': .01}
                                   for i, N in enumerate(N_GRILLE, 1)}}
    v2 = migrer_vers_v2(legacy)
    N, mu, _ = extraire_courbe(v2, 'graphmae_fewshot')
    assert N == N_GRILLE
    assert mu == pytest.approx([.1, .2, .3])


def test_migration_renomme_la_cle_generique_results():
    legacy = {
        'baseline': 'AttrMasking',
        'target': 'A2A (ChEMBL251)',
        'N_values': N_GRILLE,
        'results': [{'mean_r': v, 'std_r': .01} for v in (.1, .2, .3)],
    }
    v2 = migrer_vers_v2(legacy)
    assert sorted(v2['methods']) == ['attrmasking']
    assert v2['target'] == 'CHEMBL251'
    assert v2['target_nom'] == 'A2A (ChEMBL251)'


def test_migration_recupere_la_cible_dans_protocol():
    legacy = {
        'protocol': {'eval_dataset': 'ChEMBL251 (A2A)', 'n_runs': 7},
        'N_values': N_GRILLE,
        'molclr_fewshot': [{'mean_r': v, 'std_r': .01} for v in (.1, .2, .3)],
    }
    v2 = migrer_vers_v2(legacy)
    assert v2['target'] == 'CHEMBL251'
    assert v2['n_runs'] == 7


def test_migration_echoue_sans_courbe():
    with pytest.raises(ValueError, match='Aucune courbe'):
        migrer_vers_v2({'temps_total_sec': 12.0, 'molecules': 50})


def test_document_v2_passe_la_migration_sans_changement():
    doc = construire_resultats(methods={'bio_jepa': _points([.1, .2, .3])})
    assert migrer_vers_v2(doc) is doc


# ── Lecture ────────────────────────────────────────────────────────────────

def test_aller_retour_disque(tmp_path):
    chemin = str(tmp_path / 'r.json')
    doc = construire_resultats(
        methods={'bio_jepa': _points([.1, .2, .3])},
        target='CHEMBL251', target_nom='A2A', n_runs=5, config={'seed': 42},
    )
    sauver_resultats(chemin, doc)
    relu = charger_resultats(chemin)
    assert relu['target'] == 'CHEMBL251'
    assert extraire_courbe(relu, 'bio_jepa') == extraire_courbe(doc, 'bio_jepa')


def test_extraire_courbe_methode_absente():
    doc = construire_resultats(methods={'bio_jepa': _points([.1, .2, .3])})
    with pytest.raises(KeyError, match='bio_jepa'):
        extraire_courbe(doc, 'molclr')


def test_extraire_courbe_metrique_non_enregistree():
    doc = construire_resultats(
        methods={'bio_jepa': _points([.1, .2, .3], avec_extras=False)})
    with pytest.raises(ValueError, match="n'est pas enregistrée"):
        extraire_courbe(doc, 'bio_jepa', metrique='rmse')


def test_extraire_courbe_metrique_inconnue():
    doc = construire_resultats(methods={'bio_jepa': _points([.1, .2, .3])})
    with pytest.raises(ValueError, match='Métrique inconnue'):
        extraire_courbe(doc, 'bio_jepa', metrique='r2')


# ── Les fichiers réels du dépôt ────────────────────────────────────────────

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURBES_REELLES = [
    ('results/few_shot_1000ep.json', 'bio_jepa'),
    ('results/few_shot_1000ep.json', 'gnn_supervise'),
    ('results/few_shot_egfr.json', 'bio_jepa'),
    ('results/few_shot_mpro.json', 'bio_jepa'),
    ('results/few_shot_100ep.json', 'bio_jepa'),
    ('results/few_shot_indomain.json', 'bio_jepa'),
    ('results/few_shot_transfer.json', 'bio_jepa'),
    ('results/baselines_graphmae_molclr.json', 'graphmae_fewshot'),
    ('results/baselines_graphmae_molclr.json', 'molclr_fewshot'),
    ('results/attrmasking_fewshot.json', 'attrmasking'),
]


@pytest.mark.parametrize('chemin,methode', COURBES_REELLES)
def test_fichiers_du_depot_lisibles(chemin, methode):
    """Toutes les courbes de results/ se lisent par le même chemin de code."""
    N, mu, sd = extraire_courbe(os.path.join(RACINE, chemin), methode)
    assert len(N) == len(mu) == len(sd) > 0
    assert N == sorted(N)
    assert all(-1.0 <= m <= 1.0 for m in mu)


def test_fichiers_du_depot_au_schema_v2():
    """La migration sur disque a bien été appliquée (pas seulement en mémoire)."""
    for chemin, _ in COURBES_REELLES:
        with open(os.path.join(RACINE, chemin), encoding='utf-8') as f:
            assert json.load(f)['schema_version'] == SCHEMA_VERSION, chemin
