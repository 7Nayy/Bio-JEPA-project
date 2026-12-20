"""
Tests de la baseline fingerprint (``fingerprint_baseline.py``).

Le test central est ``test_split_identique_a_random_split`` : si la
reconstruction du découpage diverge de celle de ``creer_dataloaders``, la
baseline n'est plus comparable à Bio-JEPA et tous les chiffres produits
sont faux.

    python -m pytest tests/test_fingerprint_baseline.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fingerprint_baseline import (  # noqa: E402
    calculer_ecfp,
    calculer_metriques,
    charger_molecules,
    construire_modele,
    experience_fewshot,
    split_identique,
)

SMILES = [
    'CCO',
    'c1ccccc1',
    'CC(=O)Oc1ccccc1C(=O)O',          # aspirine
    'CN1C=NC2=C1C(=O)N(C)C(=O)N2C',   # caféine
    'CC(C)Cc1ccc(cc1)C(C)C(=O)O',     # ibuprofène
]


# ── Reproduction du split ──────────────────────────────────────────────────

@pytest.mark.parametrize('n,seed', [(8424, 42), (1000, 42), (997, 7), (53, 0)])
def test_split_identique_a_random_split(n, seed):
    """
    La reconstruction doit égaler torch.utils.data.random_split, que
    creer_dataloaders utilise. C'est la garantie que la baseline est
    évaluée sur exactement le même test set que Bio-JEPA.
    """
    train_ratio, val_ratio = 0.8, 0.1
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    attendus = random_split(
        list(range(n)), [n_train, n_val, n - n_train - n_val],
        generator=torch.Generator().manual_seed(seed),
    )
    obtenus = split_identique(n, train_ratio, val_ratio, seed)
    for attendu, obtenu in zip(attendus, obtenus):
        assert np.array_equal(np.asarray(attendu.indices), obtenu)


def test_split_partitionne_sans_recouvrement():
    tr, va, te = split_identique(1000, 0.8, 0.1, 42)
    assert len(tr) + len(va) + len(te) == 1000
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te)
    assert set(va).isdisjoint(te)
    assert set(np.concatenate([tr, va, te])) == set(range(1000))


def test_split_deterministe():
    assert all(np.array_equal(a, b) for a, b in
               zip(split_identique(500, .8, .1, 42),
                   split_identique(500, .8, .1, 42)))


# ── Fingerprints ───────────────────────────────────────────────────────────

def test_ecfp_forme_et_type():
    X = calculer_ecfp(SMILES, radius=2, n_bits=256, counts=False)
    assert X.shape == (len(SMILES), 256)
    assert X.dtype == np.uint8
    assert set(np.unique(X)) <= {0, 1}
    assert X.sum() > 0


def test_ecfp_counts_peut_depasser_un():
    X = calculer_ecfp(['CCCCCCCCCC'], radius=2, n_bits=256, counts=True)
    assert X.dtype == np.uint16
    assert X.max() > 1


def test_ecfp_deterministe():
    a = calculer_ecfp(SMILES, 2, 256, False)
    b = calculer_ecfp(SMILES, 2, 256, False)
    assert np.array_equal(a, b)


def test_ecfp_molecules_differentes_fingerprints_differents():
    X = calculer_ecfp(SMILES, 2, 2048, False)
    assert len({tuple(ligne) for ligne in X}) == len(SMILES)


# ── Métriques ──────────────────────────────────────────────────────────────

def test_metriques_prediction_parfaite():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = calculer_metriques(y, y.copy())
    assert m['pearson_r'] == pytest.approx(1.0)
    assert m['rmse'] == pytest.approx(0.0)
    assert m['mae'] == pytest.approx(0.0)


def test_metriques_prediction_constante_ne_leve_pas():
    """À N=10 la forêt peut prédire une constante : r indéfini → 0, pas NaN."""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = calculer_metriques(y, np.full(4, 2.5))
    assert m['pearson_r'] == 0.0
    assert m['spearman_r'] == 0.0
    assert np.isfinite(m['rmse']) and m['rmse'] > 0


def test_metriques_rmse_et_mae():
    y = np.array([0.0, 0.0])
    m = calculer_metriques(y, np.array([3.0, -4.0]))
    assert m['rmse'] == pytest.approx(np.sqrt(12.5))
    assert m['mae'] == pytest.approx(3.5)


# ── Modèles ────────────────────────────────────────────────────────────────

def test_construire_modele_rejette_nom_inconnu():
    with pytest.raises(ValueError, match='Modèle inconnu'):
        construire_modele('xgboost', seed=0, n_jobs=1)


@pytest.mark.parametrize('nom', ['rf', 'gbm'])
def test_construire_modele_reproductible(nom):
    rng = np.random.default_rng(0)
    X, y = rng.random((40, 8)), rng.random(40)
    preds = []
    for _ in range(2):
        m = construire_modele(nom, seed=7, n_jobs=1)
        m.fit(X, y)
        preds.append(m.predict(X))
    assert np.allclose(preds[0], preds[1])


# ── Boucle few-shot ────────────────────────────────────────────────────────

def test_experience_fewshot_structure_et_agregation():
    rng = np.random.default_rng(0)
    X_train = rng.random((80, 16))
    y_train = X_train[:, 0] * 3 + rng.normal(0, .05, 80)
    X_test = rng.random((40, 16))
    y_test = X_test[:, 0] * 3

    res = experience_fewshot(X_train, y_train, X_test, y_test,
                             N=20, n_runs=3, modele='rf', n_jobs=1,
                             verbose=False)
    # Une passe renvoie la moyenne des runs par métrique ; l'agrégation entre
    # graines de split (avec IC) est faite par l'appelant.
    assert sorted(res) == ['mae', 'pearson_r', 'rmse', 'spearman_r']
    assert all(np.isfinite(v) for v in res.values())
    # Signal volontairement facile : la corrélation doit être forte.
    assert res['pearson_r'] > 0.7


def test_experience_fewshot_reproductible():
    rng = np.random.default_rng(1)
    X_train, y_train = rng.random((60, 8)), rng.random(60)
    X_test, y_test = rng.random((30, 8)), rng.random(30)
    args = dict(N=15, n_runs=2, modele='rf', n_jobs=1, verbose=False)
    a = experience_fewshot(X_train, y_train, X_test, y_test, **args)
    b = experience_fewshot(X_train, y_train, X_test, y_test, **args)
    assert a == b


# ── Chargement du CSV ──────────────────────────────────────────────────────

def test_charger_molecules_filtre_les_smiles_invalides(tmp_path):
    csv = tmp_path / 'd.csv'
    csv.write_text('smiles,pchembl_value\nCCO,5.0\nnot_a_smiles,6.0\nc1ccccc1,7.0\n',
                   encoding='utf-8')
    smiles, y = charger_molecules(str(csv))
    assert smiles == ['CCO', 'c1ccccc1']
    assert np.array_equal(y, np.array([5.0, 7.0]))


def test_charger_molecules_accepte_la_colonne_affinite(tmp_path):
    csv = tmp_path / 'd.csv'
    csv.write_text('smiles,affinite\nCCO,5.0\n', encoding='utf-8')
    _, y = charger_molecules(str(csv))
    assert y.tolist() == [5.0]


def test_charger_molecules_exige_une_colonne_affinite(tmp_path):
    csv = tmp_path / 'd.csv'
    csv.write_text('smiles,autre\nCCO,5.0\n', encoding='utf-8')
    with pytest.raises(ValueError, match='pchembl_value'):
        charger_molecules(str(csv))


RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_CHEMBL = os.path.join(RACINE, 'data', 'chembl', 'raw', 'chembl_data.csv')


@pytest.mark.skipif(not os.path.exists(CSV_CHEMBL), reason='cache ChEMBL absent')
def test_csv_du_depot_sans_smiles_invalide():
    """
    Le cache CHEMBL251 ne perd aucune molécule au filtre RDKit : la baseline
    indexe donc exactement les mêmes 8 424 molécules que le dataset PyG.
    """
    smiles, y = charger_molecules(CSV_CHEMBL)
    assert len(smiles) == len(y) == 8424
