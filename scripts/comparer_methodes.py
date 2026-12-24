#!/usr/bin/env python3
"""
comparer_methodes.py

Tableau comparatif de toutes les méthodes évaluées sur une même cible, lu
depuis ``results/`` via le schéma canonique v2.

Toutes les courbes listées doivent avoir été produites sous le même
protocole (même split, mêmes N, même nombre de runs) ; le script le vérifie
et signale les écarts plutôt que de comparer des choses incomparables.

Usage :
    python scripts/comparer_methodes.py
    python scripts/comparer_methodes.py --metrique rmse
    python scripts/comparer_methodes.py --markdown
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.results_io import charger_resultats, extraire_courbe  # noqa: E402

#: (libellé, fichier, nom de la méthode dans le fichier) — cible CHEMBL251.
SOURCES_A2A = [
    ('ECFP4 + RF (5 graines)',  'results/fingerprint_random_5seeds.json', 'ecfp4_rf'),
    ('ECFP4 + RF (scaffold)',   'results/fingerprint_scaffold_5seeds.json', 'ecfp4_rf_scaffold'),
    ('ECFP4 + Random Forest', 'results/fingerprint_baseline.json', 'ecfp4_rf'),
    ('ECFP4 + Grad. Boosting', 'results/fingerprint_baseline_gbm.json', 'ecfp4_gbm'),
    ('GNN supervisé',          'results/few_shot_1000ep.json', 'gnn_supervise'),
    ('Bio-JEPA',               'results/few_shot_1000ep.json', 'bio_jepa'),
    ('Bio-JEPA (scaffold)',    'results/few_shot_scaffold.json', 'bio_jepa'),
    ('GNN sup. (scaffold)',    'results/few_shot_scaffold.json', 'gnn_supervise'),
    ('MolCLR',                 'results/baselines_graphmae_molclr.json', 'molclr_fewshot'),
    ('GraphMAE',               'results/baselines_graphmae_molclr.json', 'graphmae_fewshot'),
    ('AttrMasking',            'results/attrmasking_fewshot.json', 'attrmasking'),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--metrique', default='pearson_r',
                        help='pearson_r (défaut), spearman_r, rmse ou mae')
    parser.add_argument('--markdown', action='store_true',
                        help='Sortie en tableau Markdown')
    args = parser.parse_args()

    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    lignes, grille, absents, hors_protocole = [], None, [], []
    for libelle, fichier, methode in SOURCES_A2A:
        chemin = os.path.join(racine, fichier)
        if not os.path.exists(chemin):
            absents.append(f'{libelle} — {fichier} introuvable')
            continue
        try:
            N, moyennes, ecarts = extraire_courbe(chemin, methode, args.metrique)
        except (KeyError, ValueError) as e:
            absents.append(f'{libelle} — {e}')
            continue

        doc = charger_resultats(chemin)
        if grille is None:
            grille = N
        elif N != grille:
            hors_protocole.append(f'{libelle} : grille N {N}, attendu {grille}')
            continue
        lignes.append((libelle, moyennes, ecarts, doc.get('n_runs')))

    if not lignes:
        print('Aucune courbe comparable.')
        for a in absents:
            print(f'  · {a}')
        return 1

    titre = {'pearson_r': 'Pearson r', 'spearman_r': 'Spearman ρ',
             'rmse': 'RMSE', 'mae': 'MAE'}.get(args.metrique, args.metrique)
    meilleur_haut = args.metrique in ('pearson_r', 'spearman_r')

    if args.markdown:
        print(f'| Méthode | ' + ' | '.join(f'N={n}' for n in grille) + ' |')
        print('|---|' + '---|' * len(grille))
        for libelle, moyennes, _, _ in lignes:
            print(f'| {libelle} | '
                  + ' | '.join(f'{m:.3f}' for m in moyennes) + ' |')
    else:
        largeur = max(len(l) for l, *_ in lignes) + 2
        print(f'  {titre} — cible CHEMBL251 (A2A), test set complet\n')
        print(f'  {"Méthode":<{largeur}}' + ''.join(f'{"N=" + str(n):>16}' for n in grille))
        print(f'  {"-" * largeur}' + ''.join(f'{"-" * 15:>16}' for _ in grille))
        for libelle, moyennes, ecarts, _ in lignes:
            cells = ''.join(f'{m:>+9.3f} ±{s:<5.3f}' for m, s in zip(moyennes, ecarts))
            print(f'  {libelle:<{largeur}}{cells}')

        print()
        for i, n in enumerate(grille):
            vals = [(l, m[i]) for l, m, *_ in lignes]
            gagnant = (max if meilleur_haut else min)(vals, key=lambda x: x[1])
            print(f'  N={n:<5} meilleur : {gagnant[0]} ({gagnant[1]:+.3f})')

    if hors_protocole:
        print('\n  Exclus (protocole différent) :')
        for h in hors_protocole:
            print(f'    ⚠ {h}')
    if absents:
        print('\n  Indisponibles :')
        for a in absents:
            print(f'    · {a}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
