"""
Tests des découpages train/val/test (``data/splits.py``) et de l'agrégation
avec intervalle de confiance (objectif O2 du mémoire).

    python -m pytest tests/test_splits.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.splits import (  # noqa: E402
    TYPES_SPLIT,
    creer_split,
    grouper_par_scaffold,
    resumer_split,
    scaffold_de_smiles,
    split_random,
    split_scaffold,
)
from evaluation.results_io import agreger_avec_ic  # noqa: E402

#: Deux familles de squelettes (benzène, pyridine) plus des acycliques.
JEU = [
    'c1ccccc1C', 'c1ccccc1CC', 'c1ccccc1CCC', 'c1ccccc1O', 'c1ccccc1N',
    'c1ccncc1C', 'c1ccncc1CC', 'c1ccncc1O',
    'CCCC', 'CCCCC', 'CCO',
]


# ── Scaffolds ──────────────────────────────────────────────────────────────

def test_scaffold_regroupe_les_analogues():
    """Même cycle, substituants différents → même scaffold."""
    assert (scaffold_de_smiles('c1ccccc1C')
            == scaffold_de_smiles('c1ccccc1CCC')
            == scaffold_de_smiles('c1ccccc1O'))


def test_scaffold_distingue_les_cycles():
    assert scaffold_de_smiles('c1ccccc1C') != scaffold_de_smiles('c1ccncc1C')


def test_scaffold_molecule_acyclique():
    assert scaffold_de_smiles('CCCC') == 'NO_SCAFFOLD'


def test_scaffold_smiles_invalide():
    assert scaffold_de_smiles('pas_un_smiles') == 'INVALID'


def test_grouper_par_scaffold_partitionne():
    groupes = grouper_par_scaffold(JEU)
    indices = sorted(i for g in groupes.values() for i in g)
    assert indices == list(range(len(JEU)))
    assert len(groupes) == 3  # benzène, pyridine, acycliques


# ── Split aléatoire ────────────────────────────────────────────────────────

@pytest.mark.parametrize('n,seed', [(8424, 42), (997, 7)])
def test_split_random_egale_random_split_de_torch(n, seed):
    """Garantit la comparabilité avec les résultats déjà dans results/."""
    n_train, n_val = int(n * .8), int(n * .1)
    attendus = random_split(list(range(n)), [n_train, n_val, n - n_train - n_val],
                            generator=torch.Generator().manual_seed(seed))
    for attendu, obtenu in zip(attendus, split_random(n, .8, .1, seed)):
        assert np.array_equal(np.asarray(attendu.indices), obtenu)


def test_split_random_change_avec_la_graine():
    a = split_random(1000, .8, .1, 42)[2]
    b = split_random(1000, .8, .1, 43)[2]
    assert not np.array_equal(a, b)


# ── Split scaffold ─────────────────────────────────────────────────────────

def _scaffolds(smiles, indices):
    return {scaffold_de_smiles(smiles[i]) for i in indices}


def test_split_scaffold_ne_partage_aucun_squelette():
    """La propriété qui justifie tout le dispositif."""
    rng = np.random.default_rng(0)
    smiles = [f'c1ccccc1{"C" * (1 + int(k))}' for k in rng.integers(1, 6, 60)]
    smiles += [f'c1ccncc1{"C" * (1 + int(k))}' for k in rng.integers(1, 6, 40)]
    for seed in range(5):
        tr, va, te = split_scaffold(smiles, .8, .1, seed)
        assert not (_scaffolds(smiles, tr) & _scaffolds(smiles, te))
        assert not (_scaffolds(smiles, tr) & _scaffolds(smiles, va))


def test_split_scaffold_partitionne_sans_perte():
    tr, va, te = split_scaffold(JEU, .6, .2, 0)
    tous = sorted([*tr, *va, *te])
    assert tous == list(range(len(JEU)))
    assert set(tr).isdisjoint(te)


def test_split_scaffold_depend_de_la_graine():
    """Sans quoi l'IC sur 5 graines serait nul, donc trompeur."""
    rng = np.random.default_rng(1)
    smiles = [f'c1ccccc1{"C" * (1 + int(k))}' for k in rng.integers(1, 9, 40)]
    smiles += [f'c1ccncc1{"C" * (1 + int(k))}' for k in rng.integers(1, 9, 40)]
    smiles += [f'C1CCCCC1{"C" * (1 + int(k))}' for k in rng.integers(1, 9, 40)]
    tests = {tuple(split_scaffold(smiles, .6, .2, s)[2]) for s in range(6)}
    assert len(tests) > 1


def test_split_scaffold_tri_est_deterministe():
    a = split_scaffold(JEU, .6, .2, 1, melanger=False)
    b = split_scaffold(JEU, .6, .2, 999, melanger=False)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_split_scaffold_deterministe_a_graine_fixe():
    a = split_scaffold(JEU, .6, .2, 3)
    b = split_scaffold(JEU, .6, .2, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


# ── creer_split ────────────────────────────────────────────────────────────

@pytest.mark.parametrize('type_split', TYPES_SPLIT)
def test_creer_split_partitionne(type_split):
    tr, va, te = creer_split(type_split, JEU, .6, .2, 0)
    assert sorted([*tr, *va, *te]) == list(range(len(JEU)))


def test_creer_split_rejette_un_type_inconnu():
    with pytest.raises(ValueError, match='Type de split inconnu'):
        creer_split('temporel', JEU, .8, .1, 0)


def test_creer_split_random_delegue_a_split_random():
    assert all(np.array_equal(a, b) for a, b in
               zip(creer_split('random', JEU, .6, .2, 5),
                   split_random(len(JEU), .6, .2, 5)))


# ── Diagnostic ─────────────────────────────────────────────────────────────

def test_resumer_split_scaffold_vs_random():
    """
    Le résumé doit distinguer les deux régimes : un split scaffold n'a aucun
    squelette partagé et 100 % de test inédit, un split aléatoire non.
    """
    rng = np.random.default_rng(2)
    smiles = [f'c1ccccc1{"C" * (1 + int(k))}' for k in rng.integers(1, 9, 60)]
    smiles += [f'c1ccncc1{"C" * (1 + int(k))}' for k in rng.integers(1, 9, 60)]
    smiles += [f'C1CCCCC1{"C" * (1 + int(k))}' for k in rng.integers(1, 9, 60)]

    sc = resumer_split(smiles, *creer_split('scaffold', smiles, .6, .2, 0))
    assert sc['scaffolds_partages_train_test'] == 0
    assert sc['fraction_test_scaffold_inedit'] == 1.0

    al = resumer_split(smiles, *creer_split('random', smiles, .6, .2, 0))
    assert al['scaffolds_partages_train_test'] > 0
    assert al['fraction_test_scaffold_inedit'] < 1.0


def test_resumer_split_compte_les_tailles():
    r = resumer_split(JEU, *creer_split('random', JEU, .6, .2, 0))
    assert r['n_train'] + r['n_val'] + r['n_test'] == len(JEU)


# ── Agrégation avec IC ─────────────────────────────────────────────────────

def test_agreger_avec_ic_structure():
    r = agreger_avec_ic([0.70, 0.72, 0.74, 0.71, 0.73])
    assert r['n'] == 5
    assert r['mean'] == pytest.approx(0.72)
    assert r['ci95_low'] < r['mean'] < r['ci95_high']


def test_agreger_avec_ic_une_seule_mesure():
    """Un IC sur une mesure n'existe pas : on ne doit pas en inventer un."""
    r = agreger_avec_ic([0.5])
    assert r == {'mean': 0.5, 'std': 0.0, 'n': 1}


def test_agreger_avec_ic_valeurs_identiques():
    r = agreger_avec_ic([0.5] * 5)
    assert r['std'] == 0.0
    assert r['ci95_low'] == r['ci95_high'] == 0.5


def test_agreger_avec_ic_plus_disperse_donne_intervalle_plus_large():
    etroit = agreger_avec_ic([0.70, 0.71, 0.70, 0.71, 0.70])
    large = agreger_avec_ic([0.50, 0.90, 0.60, 0.85, 0.65])
    assert (large['ci95_high'] - large['ci95_low']
            > etroit['ci95_high'] - etroit['ci95_low'])


def test_agreger_avec_ic_refuse_une_liste_vide():
    with pytest.raises(ValueError, match='Aucune valeur'):
        agreger_avec_ic([])


def test_ic_transite_par_point_courbe():
    """Les bornes doivent survivre à l'écriture dans le schéma v2."""
    from evaluation.results_io import point_courbe
    p = point_courbe(10, pearson_r=agreger_avec_ic([0.70, 0.72, 0.74]))
    assert set(p['pearson_r']) == {'mean', 'std', 'n', 'ci95_low', 'ci95_high'}
