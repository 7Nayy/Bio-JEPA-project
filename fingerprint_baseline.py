"""
fingerprint_baseline.py

Baseline « fingerprint classique » : ECFP (Morgan) + Random Forest ou
Gradient Boosting, évaluée exactement sous le même protocole few-shot que
Bio-JEPA et le GNN supervisé.

Pourquoi cette baseline
───────────────────────
En QSAR, un ECFP suivi d'un modèle d'arbres reste une référence redoutable,
en particulier en régime peu étiqueté : les arbres n'ont pas besoin de
beaucoup d'exemples et le fingerprint ne s'entraîne pas. Toute affirmation
du type « le pré-entraînement auto-supervisé aide » doit donc la dépasser,
pas seulement dépasser les autres méthodes SSL. C'est l'objectif O4 du
mémoire.

Équité de la comparaison
────────────────────────
Le découpage est reproduit à l'identique de ``few_shot_eval.py`` :

  • même ordre de molécules   → lignes du CSV, SMILES invalides RDKit retirés
                                 (même filtre que ``ChEMBLDataset.process``)
  • même split 80/10/10        → ``torch.randperm`` avec la même graine
                                 (c'est ce qu'utilise ``random_split``)
  • mêmes N, mêmes runs        → sous-échantillonnage ``default_rng(42 + run)``
  • mêmes métriques            → Pearson r, Spearman ρ, RMSE, MAE sur le test
                                 set complet

``--verifier-split`` recoupe le split reconstruit avec celui qu'obtient
``creer_dataloaders`` et s'arrête si les deux divergent.

La baseline n'a pas de set de validation à exploiter (pas d'early stopping) ;
le split val est donc calculé puis laissé de côté, pour que le test set soit
rigoureusement le même que celui des autres méthodes.

Usage :
    python fingerprint_baseline.py --target CHEMBL251 \\
        --save-json results/fingerprint_baseline.json

    # Gradient boosting au lieu de la forêt aléatoire
    python fingerprint_baseline.py --model gbm --save-json results/fp_gbm.json

    # Fingerprints de comptage, rayon 3, 4096 bits
    python fingerprint_baseline.py --radius 3 --n-bits 4096 --counts
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from data.splits import TYPES_SPLIT, creer_split, resumer_split
from evaluation.results_io import (
    agreger_avec_ic,
    construire_provenance,
    construire_resultats,
    point_courbe,
    sauver_resultats,
)

RDLogger.DisableLog('rdApp.*')

#: Noms lisibles des cibles ChEMBL rencontrées dans le projet.
NOMS_CIBLES = {
    'CHEMBL251': 'Récepteur A2A (adénosine)',
    'CHEMBL203': 'EGFR',
    'CHEMBL205': 'HER2 / Anhydrase carbonique II',
    'CHEMBL240': 'hERG',
    'CHEMBL325': 'Mpro (SARS-CoV-2)',
}


def nom_cible(target_id: str) -> str:
    return NOMS_CIBLES.get(target_id, target_id)


# ---------------------------------------------------------------------------
# Données — même ordre et même filtre que ChEMBLDataset
# ---------------------------------------------------------------------------

def charger_molecules(csv_path: str) -> tuple[list[str], np.ndarray]:
    """
    Lit le CSV ChEMBL et retire les SMILES que RDKit rejette.

    Le filtre est le même que ``ChEMBLDataset.process`` (``MolFromSmiles``
    renvoie None → molécule ignorée) et l'ordre est celui du CSV, donc la
    liste produite ici est indexée comme le dataset PyG.

    Args:
        csv_path: CSV avec les colonnes 'smiles' et 'pchembl_value'.

    Returns:
        (smiles_valides, affinites).

    Raises:
        ValueError: Si la colonne d'affinité est absente.
    """
    df = pd.read_csv(csv_path)
    if 'pchembl_value' not in df.columns:
        if 'affinite' in df.columns:
            df = df.rename(columns={'affinite': 'pchembl_value'})
        else:
            raise ValueError(
                "CSV invalide : colonne 'pchembl_value' ou 'affinite' requise."
            )

    smiles, y, n_invalides = [], [], 0
    for brut, affinite in zip(df['smiles'], df['pchembl_value']):
        s = str(brut).strip()
        if Chem.MolFromSmiles(s) is None:
            n_invalides += 1
            continue
        smiles.append(s)
        y.append(float(affinite))

    print(f"[Données] {len(smiles)} molécules valides | "
          f"{n_invalides} SMILES invalides ignorés.")
    return smiles, np.asarray(y, dtype=np.float64)


def split_identique(n: int, train_ratio: float, val_ratio: float,
                    seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split aléatoire identique à ``creer_dataloaders``.

    Conservé pour compatibilité ; délègue à ``data.splits.split_random``.
    """
    from data.splits import split_random
    return split_random(n, train_ratio, val_ratio, seed)


def verifier_split(dataset, idx_train, idx_val, idx_test,
                   train_ratio, val_ratio, seed) -> None:
    """
    Recoupe le split reconstruit avec celui de ``creer_dataloaders``.

    Raises:
        AssertionError: Si les deux découpages diffèrent.
    """
    from data.chembl_dataset import creer_dataloaders
    loaders = creer_dataloaders(dataset, train_ratio=train_ratio,
                                val_ratio=val_ratio, batch_size=32, seed=seed)
    for nom, loader, attendu in zip(('train', 'val', 'test'), loaders,
                                    (idx_train, idx_val, idx_test)):
        obtenu = np.asarray(loader.dataset.indices)
        assert np.array_equal(obtenu, attendu), (
            f"Le split '{nom}' diffère de creer_dataloaders "
            f"({len(obtenu)} vs {len(attendu)} éléments)"
        )
    print("[Split] Identique à celui de few_shot_eval.py ✓")


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------

def calculer_ecfp(smiles: list[str], radius: int, n_bits: int,
                  counts: bool) -> np.ndarray:
    """
    Fingerprints Morgan (ECFP) pour une liste de SMILES.

    Args:
        smiles : SMILES valides (déjà filtrés).
        radius : Rayon Morgan. 2 → ECFP4, 3 → ECFP6.
        n_bits : Taille du vecteur replié.
        counts : True pour des comptages, False pour des bits binaires.

    Returns:
        Matrice [len(smiles), n_bits], en uint8 (bits) ou uint16 (comptages).
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    dtype = np.uint16 if counts else np.uint8
    X = np.zeros((len(smiles), n_bits), dtype=dtype)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        fp = (gen.GetCountFingerprintAsNumPy(mol) if counts
              else gen.GetFingerprintAsNumPy(mol))
        X[i] = fp.astype(dtype)
    return X


# ---------------------------------------------------------------------------
# Modèle et métriques
# ---------------------------------------------------------------------------

def construire_modele(nom: str, seed: int, n_jobs: int):
    """Instancie le régresseur demandé ('rf' ou 'gbm')."""
    if nom == 'rf':
        return RandomForestRegressor(
            n_estimators=500, min_samples_leaf=1, max_features='sqrt',
            random_state=seed, n_jobs=n_jobs,
        )
    if nom == 'gbm':
        return GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=seed,
        )
    raise ValueError(f"Modèle inconnu : {nom!r} (attendu 'rf' ou 'gbm')")


def calculer_metriques(y_vrai: np.ndarray, y_pred: np.ndarray) -> dict:
    """Pearson r, Spearman ρ, RMSE et MAE."""
    # Une prédiction constante rend la corrélation indéfinie : cela arrive
    # réellement à N=10, où la forêt peut prédire la même valeur partout.
    if np.std(y_pred) < 1e-12 or np.std(y_vrai) < 1e-12:
        r = rho = 0.0
    else:
        r = float(stats.pearsonr(y_vrai, y_pred)[0])
        rho = float(stats.spearmanr(y_vrai, y_pred)[0])
    résidu = y_pred - y_vrai
    return {
        'pearson_r' : r,
        'spearman_r': rho,
        'rmse'      : float(np.sqrt(np.mean(résidu ** 2))),
        'mae'       : float(np.mean(np.abs(résidu))),
    }


def _agreger(valeurs: list[dict], cle: str) -> dict:
    v = np.asarray([x[cle] for x in valeurs], dtype=np.float64)
    return {'mean': float(v.mean()), 'std': float(v.std())}


def experience_fewshot(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    N: int, n_runs: int, modele: str, n_jobs: int, verbose: bool = True,
) -> dict:
    """
    Entraîne le modèle sur N exemples, n_runs fois, et moyenne les métriques.

    Le tirage des N exemples utilise ``default_rng(42 + run)``, exactement
    comme ``few_shot_eval.py``, donc chaque run voit les mêmes molécules que
    Bio-JEPA et le GNN supervisé pour ce run et ce split.

    Returns:
        {metrique: moyenne sur les n_runs}. L'agrégation entre graines de
        split, avec intervalle de confiance, est faite par l'appelant.
    """
    par_run = []
    for run in range(n_runs):
        rng = np.random.default_rng(seed=42 + run)
        idx = rng.choice(len(X_train), size=N, replace=False)

        reg = construire_modele(modele, seed=1000 + run, n_jobs=n_jobs)
        reg.fit(X_train[idx], y_train[idx])
        m = calculer_metriques(y_test, reg.predict(X_test))
        par_run.append(m)
        if verbose:
            print(f"      run {run + 1}/{n_runs}  r={m['pearson_r']:+.4f}")

    return {cle: float(np.mean([x[cle] for x in par_run]))
            for cle in ('pearson_r', 'spearman_r', 'rmse', 'mae')}


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description='Baseline fingerprint (ECFP + RF/GBM), protocole few-shot',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--config', default='configs/default.yaml',
                        help='Fichier de configuration (défaut: configs/default.yaml)')
    parser.add_argument('--csv', default=None,
                        help="CSV local (défaut: <root>/raw/chembl_data.csv)")
    parser.add_argument('--target', default='CHEMBL251',
                        help='ID de cible ChEMBL (défaut: CHEMBL251 — A2A)')
    parser.add_argument('--model', choices=('rf', 'gbm'), default='rf',
                        help="'rf' = Random Forest, 'gbm' = Gradient Boosting")
    parser.add_argument('--radius', type=int, default=2,
                        help='Rayon Morgan : 2 → ECFP4, 3 → ECFP6 (défaut: 2)')
    parser.add_argument('--n-bits', type=int, default=2048,
                        help='Taille du fingerprint (défaut: 2048)')
    parser.add_argument('--counts', action='store_true',
                        help='Fingerprints de comptage au lieu de binaires')
    parser.add_argument('--n-values', default='10,50,100,200,500,1000',
                        help='Valeurs de N séparées par des virgules')
    parser.add_argument('--n-runs', type=int, default=5,
                        help='Sous-échantillonnages par N et par split (défaut: 5)')
    parser.add_argument('--split', choices=TYPES_SPLIT, default='random',
                        help="'random' (comme les résultats existants),\n"
                             "'scaffold' (Bemis-Murcko, dépend de la graine),\n"
                             "'scaffold_tri' (Bemis-Murcko déterministe)")
    parser.add_argument('--split-seeds', default='42,43,44,45,46',
                        help='Graines de split, séparées par des virgules.\n'
                             "L'IC à 95 %% est calculé sur ces graines (O2).")
    parser.add_argument('--n-jobs', type=int, default=-1,
                        help='Cœurs pour la forêt aléatoire (défaut: tous)')
    parser.add_argument('--verifier-split', action='store_true',
                        help='Recouper le split avec creer_dataloaders (charge PyG)')
    parser.add_argument('--save-json', default=None,
                        help='Sauvegarder les résultats (schéma v2)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    cfg_d = config['donnees']

    csv_path = args.csv or os.path.join(cfg_d['root'], 'raw', 'chembl_data.csv')
    N_values = [int(n) for n in args.n_values.split(',')]

    cible_label = f"{args.target} — {nom_cible(args.target)}"
    nom_fp = f"ECFP{2 * args.radius}{'-counts' if args.counts else ''}"
    print('=' * 70)
    print('  Baseline fingerprint — protocole few-shot')
    print(f'  Cible    : {cible_label}')
    print(f'  Features : {nom_fp}, {args.n_bits} bits')
    print(f'  Modèle   : {"Random Forest" if args.model == "rf" else "Gradient Boosting"}')
    print(f'  Split    : {args.split}, graines {args.split_seeds}')
    print(f'  N ∈ {N_values}  │  {args.n_runs} runs par N et par graine')
    print('=' * 70)

    # ── Données ────────────────────────────────────────────────────────────
    smiles, y = charger_molecules(csv_path)

    t0 = time.time()
    X = calculer_ecfp(smiles, args.radius, args.n_bits, args.counts)
    print(f"  Fingerprints : {X.shape} en {time.time() - t0:.1f}s "
          f"({float((X > 0).mean()):.1%} de bits actifs)")

    seeds = [int(g) for g in args.split_seeds.split(',')]
    if args.split == 'scaffold_tri' and len(seeds) > 1:
        # Le split déterministe ignore la graine : répéter ne produirait que
        # cinq fois la même mesure et un IC nul, donc trompeur.
        print("  ⚠ split 'scaffold_tri' déterministe → une seule graine retenue")
        seeds = seeds[:1]

    # ── Boucle : une passe complète par graine de split ────────────────────
    #   Pour chaque graine : un split, puis n_runs sous-échantillonnages par N.
    #   On moyenne les runs au sein d'une graine, puis on agrège entre graines
    #   avec un intervalle de confiance de Student — l'IC décrit donc la
    #   variabilité due au découpage, ce que demande l'objectif O2.
    par_seed: dict[int, list[dict]] = {}
    resumes = []
    t_total = time.time()

    for seed in seeds:
        idx_train, idx_val, idx_test = creer_split(
            args.split, smiles, cfg_d['train_ratio'], cfg_d['val_ratio'], seed,
        )
        resume = resumer_split(smiles, idx_train, idx_val, idx_test)
        resumes.append({'seed': seed, **resume})

        print(f"\n  ══ Graine de split {seed} ══  "
              f"train {resume['n_train']:,} │ val {resume['n_val']:,} (inutilisé) "
              f"│ test {resume['n_test']:,}")
        print(f"     scaffolds partagés train/test : "
              f"{resume['scaffolds_partages_train_test']}  │  "
              f"test de scaffold inédit : "
              f"{resume['fraction_test_scaffold_inedit']:.1%}")

        if args.verifier_split:
            if args.split != 'random':
                print("     (--verifier-split ne s'applique qu'au split random)")
            else:
                from data.chembl_dataset import ChEMBLDataset
                dataset = ChEMBLDataset(root=cfg_d['root'], csv_path=args.csv,
                                        target_chembl_id=args.target)
                verifier_split(dataset, idx_train, idx_val, idx_test,
                               cfg_d['train_ratio'], cfg_d['val_ratio'], seed)

        X_train, y_train = X[idx_train], y[idx_train]
        X_test, y_test = X[idx_test], y[idx_test]
        N_utiles = [N for N in N_values if N <= len(X_train)]

        mesures = []
        for N in N_utiles:
            print(f"    ── N = {N}")
            mesures.append(experience_fewshot(
                X_train, y_train, X_test, y_test, N=N, n_runs=args.n_runs,
                modele=args.model, n_jobs=args.n_jobs, verbose=False,
            ))
            print(f"       r={mesures[-1]['pearson_r']:+.4f}  "
                  f"ρ={mesures[-1]['spearman_r']:+.4f}  "
                  f"RMSE={mesures[-1]['rmse']:.4f}")
        par_seed[seed] = mesures
        N_values = N_utiles

    duree = time.time() - t_total

    # ── Agrégation entre graines, avec IC 95 % ─────────────────────────────
    resultats = []
    for i, _N in enumerate(N_values):
        resultats.append({
            cle: agreger_avec_ic([par_seed[s][i][cle] for s in seeds])
            for cle in ('pearson_r', 'spearman_r', 'rmse', 'mae')
        })

    # ── Tableau ────────────────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print(f"  Résultats — {cible_label} — split {args.split}, "
          f"{len(seeds)} graine(s) × {args.n_runs} runs")
    print(f"{'=' * 78}")
    entete_ic = 'IC 95 %' if len(seeds) > 1 else '(1 graine)'
    print(f"  {'N':>6}  {'Pearson r':>10}  {entete_ic:>18}  "
          f"{'Spearman ρ':>10}  {'RMSE':>8}")
    print(f"  {'-' * 6}  {'-' * 10}  {'-' * 18}  {'-' * 10}  {'-' * 8}")
    for N, res in zip(N_values, resultats):
        r = res['pearson_r']
        ic = (f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]"
              if 'ci95_low' in r else '—')
        print(f"  {N:>6}  {r['mean']:>+10.4f}  {ic:>18}  "
              f"{res['spearman_r']['mean']:>+10.4f}  {res['rmse']['mean']:>8.4f}")
    print(f"\n  Temps total : {duree:.1f}s (CPU)")

    # ── Sauvegarde ─────────────────────────────────────────────────────────
    if args.save_json:
        suffixe = '' if args.split == 'random' else f'_{args.split}'
        methode = f"{nom_fp.lower().replace('-', '_')}_{args.model}{suffixe}"
        doc = construire_resultats(
            methods={
                methode: [
                    point_courbe(N, pearson_r=r['pearson_r'],
                                 spearman_r=r['spearman_r'],
                                 rmse=r['rmse'], mae=r['mae'])
                    for N, r in zip(N_values, resultats)
                ]
            },
            target=args.target,
            target_nom=nom_cible(args.target),
            n_runs=args.n_runs,
            N_values=N_values,
            config={
                'features'   : nom_fp,
                'radius'     : args.radius,
                'n_bits'     : args.n_bits,
                'counts'     : bool(args.counts),
                'model'      : args.model,
                'target'     : args.target,
                'split'      : args.split,
                'split_ratios': f"{cfg_d['train_ratio']}/{cfg_d['val_ratio']}"
                                f"/{1 - cfg_d['train_ratio'] - cfg_d['val_ratio']:.2f}",
                'split_seeds': seeds,
                'ic'         : 'Student 95 % sur les graines de split'
                               if len(seeds) > 1 else None,
                'splits'     : resumes,
                'csv'        : csv_path,
                'duree_sec'  : round(duree, 1),
            },
            provenance=construire_provenance(script='fingerprint_baseline.py',
                                             dispositif='cpu'),
        )
        sauver_resultats(args.save_json, doc)
        print(f"  Résultats sauvegardés → {args.save_json}  (schéma v2)")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
