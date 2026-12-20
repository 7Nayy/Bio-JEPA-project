#!/usr/bin/env python3
"""
migrer_resultats.py

Réécrit les fichiers JSON de ``results/`` au schéma canonique v2
(voir ``evaluation/results_io.py``).

La migration ne fabrique aucune donnée : les métriques que les scripts
d'origine n'ont jamais enregistrées (Spearman, RMSE) restent à ``null``, et
``target`` reste ``null`` quand le fichier ne le portait pas — un nom de
fichier n'est pas une source fiable.

Usage :
    python scripts/migrer_resultats.py --dry-run      # montre ce qui changerait
    python scripts/migrer_resultats.py                # réécrit results/*.json
    python scripts/migrer_resultats.py results/a.json results/b.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.results_io import (  # noqa: E402
    SCHEMA_VERSION,
    migrer_vers_v2,
    sauver_resultats,
)


def _empreinte(chemin: str) -> str:
    with open(chemin, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('fichiers', nargs='*',
                        help='Fichiers à migrer (défaut : results/*.json)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Afficher sans écrire')
    args = parser.parse_args()

    fichiers = args.fichiers or sorted(glob.glob('results/*.json'))
    if not fichiers:
        print('Aucun fichier à migrer.')
        return 0

    # Les doublons octet pour octet sont signalés : ils trahissent un résultat
    # écrasé par un autre (cas connu de few_shot_100ep / few_shot_transfer).
    par_empreinte: dict[str, list[str]] = {}
    for f in fichiers:
        par_empreinte.setdefault(_empreinte(f), []).append(f)

    migres, ignores, echecs = [], [], []
    for chemin in fichiers:
        try:
            with open(chemin, encoding='utf-8') as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            echecs.append((chemin, f'{type(e).__name__}: {e}'))
            continue

        if doc.get('schema_version') == SCHEMA_VERSION:
            ignores.append(chemin)
            continue

        try:
            v2 = migrer_vers_v2(doc, origine=chemin)
        except ValueError as e:
            # Fichiers qui ne sont pas des courbes few-shot (répositionnement,
            # AutoDock, ablations) : laissés tels quels.
            ignores.append(f'{chemin}  (hors périmètre : {e})')
            continue

        jumeaux = [f for f in par_empreinte[_empreinte(chemin)] if f != chemin]
        if jumeaux:
            v2['provenance']['doublon_octet_pour_octet'] = sorted(jumeaux)
            v2['provenance']['avertissement'] = (
                "Ce fichier était identique octet pour octet à "
                f"{', '.join(sorted(jumeaux))} avant migration : l'un des deux "
                "runs a probablement été écrasé. À régénérer."
            )

        if args.dry_run:
            methodes = sorted(v2['methods'])
            print(f'→ {chemin}\n    target={v2["target"]}  methods={methodes}'
                  + (f'\n    ⚠ doublon de {jumeaux}' if jumeaux else ''))
        else:
            sauver_resultats(chemin, v2)
        migres.append(chemin)

    print()
    print(f'  Migrés{" (simulation)" if args.dry_run else ""} : {len(migres)}')
    for f in migres:
        print(f'    ✓ {f}')
    if ignores:
        print(f'  Inchangés : {len(ignores)}')
        for f in ignores:
            print(f'    · {f}')
    if echecs:
        print(f'  Échecs : {len(echecs)}')
        for f, err in echecs:
            print(f'    ✗ {f} — {err}')
    return 1 if echecs else 0


if __name__ == '__main__':
    raise SystemExit(main())
