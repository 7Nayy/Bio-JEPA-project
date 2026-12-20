#!/usr/bin/env python3
"""
verifier_resultats.py

Vérifie que tous les fichiers de courbes de ``results/`` se lisent au schéma
canonique v2, et signale ce qui nuit à la reproductibilité (objectif O1) :
métadonnées manquantes, provenance absente, doublons octet pour octet.

Sort en code 1 si au moins un fichier est illisible — utilisable en CI.

Usage :
    python scripts/verifier_resultats.py
    python scripts/verifier_resultats.py --strict   # les avertissements échouent
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.results_io import METRIQUES, charger_resultats  # noqa: E402

#: Fichiers de results/ qui ne sont pas des courbes few-shot.
HORS_PERIMETRE = (
    'ablation_results.json',
    'autodock_benchmark.json',
    'autodock_benchmark_real.json',
    'repositioning_results.json',
)


def _empreinte(chemin: str) -> str:
    with open(chemin, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--strict', action='store_true',
                        help='Traiter les avertissements comme des erreurs')
    args = parser.parse_args()

    fichiers = [
        f for f in sorted(glob.glob('results/*.json'))
        if os.path.basename(f) not in HORS_PERIMETRE
    ]
    if not fichiers:
        print('Aucun fichier de courbe dans results/.')
        return 0

    par_empreinte: dict[str, list[str]] = {}
    for f in fichiers:
        par_empreinte.setdefault(_empreinte(f), []).append(f)

    erreurs, avertissements = [], []

    print(f'  {"Fichier":<38} {"Cible":<12} {"n_runs":>6}  Méthodes')
    print(f'  {"-" * 38} {"-" * 12} {"-" * 6}  {"-" * 28}')

    for chemin in fichiers:
        nom = os.path.basename(chemin)
        try:
            doc = charger_resultats(chemin)
        except Exception as e:                      # noqa: BLE001 — on rapporte tout
            erreurs.append(f'{nom} : illisible — {type(e).__name__}: {e}')
            print(f'  {nom:<38} ✗ illisible')
            continue

        methodes = sorted(doc['methods'])
        cible = doc.get('target') or '—'
        n_runs = doc.get('n_runs')
        print(f'  {nom:<38} {cible:<12} {str(n_runs or "—"):>6}  {", ".join(methodes)}')

        if doc.get('target') is None:
            avertissements.append(f'{nom} : cible inconnue (champ target à null)')
        if not doc.get('n_runs'):
            avertissements.append(f'{nom} : n_runs non renseigné')
        if not (doc.get('provenance') or {}).get('git_commit'):
            avertissements.append(f'{nom} : provenance sans commit git')

        manquantes = sorted({
            m for pts in doc['methods'].values() for p in pts
            for m in METRIQUES if p.get(m) is None
        })
        if manquantes:
            avertissements.append(
                f'{nom} : métriques jamais enregistrées — {", ".join(manquantes)}'
            )

        jumeaux = [f for f in par_empreinte[_empreinte(chemin)] if f != chemin]
        if jumeaux:
            erreurs.append(
                f'{nom} : identique octet pour octet à {", ".join(jumeaux)} — '
                f'un des deux runs a été écrasé'
            )
        elif (doc.get('provenance') or {}).get('doublon_octet_pour_octet'):
            avertissements.append(
                f'{nom} : était un doublon de '
                f'{", ".join(doc["provenance"]["doublon_octet_pour_octet"])} '
                f'avant migration — à régénérer'
            )

    print()
    if avertissements:
        print(f'  Avertissements ({len(avertissements)}) :')
        for a in avertissements:
            print(f'    ⚠ {a}')
    if erreurs:
        print(f'  Erreurs ({len(erreurs)}) :')
        for e in erreurs:
            print(f'    ✗ {e}')
    if not erreurs and not avertissements:
        print('  Tout est conforme.')

    if erreurs:
        return 1
    return 1 if (args.strict and avertissements) else 0


if __name__ == '__main__':
    raise SystemExit(main())
