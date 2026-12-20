"""
splits.py

Découpages train/val/test partagés par toutes les méthodes évaluées.

Pourquoi ce module
──────────────────
Jusqu'ici, tout le projet utilisait un unique split aléatoire 80/10/10 avec
la graine 42. Un split aléatoire place presque toujours des analogues
proches de chaque molécule de test dans le train : le modèle interpole au
sein de séries chimiques qu'il a déjà vues, et les scores sont optimistes.
C'est le biais que le TD1 pointe explicitement.

Un split par **scaffold de Bemis-Murcko** regroupe les molécules par
squelette et n'envoie jamais deux molécules du même squelette de part et
d'autre de la frontière. Le test set contient donc des châssis chimiques
absents du train, ce qui est la situation réelle d'un projet de découverte.
C'est l'objectif O2 du mémoire.

Deux variantes de scaffold
──────────────────────────
``scaffold``        Les groupes sont mélangés avec la graine donnée avant
                    remplissage. C'est le « balanced / random scaffold
                    split » usuel : il change avec la graine, donc il permet
                    de répéter l'expérience et de produire un intervalle de
                    confiance.
``scaffold_tri``    Groupes rangés du plus gros au plus petit, sans aléa
                    (le split déterministe de MoleculeNet). Même résultat à
                    chaque appel : la graine est ignorée.

Le split ``random`` reproduit exactement ``creer_dataloaders`` (même
``torch.randperm``, même graine), pour rester comparable aux résultats déjà
publiés dans ``results/``.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

TYPES_SPLIT = ('random', 'scaffold', 'scaffold_tri')


# ---------------------------------------------------------------------------
# Scaffolds
# ---------------------------------------------------------------------------

def scaffold_de_smiles(smiles: str, inclure_chiralite: bool = False) -> str:
    """
    Scaffold de Bemis-Murcko d'un SMILES.

    Args:
        smiles             : La molécule.
        inclure_chiralite  : Conserver la stéréochimie dans le scaffold.

    Returns:
        Le SMILES du scaffold. Les molécules acycliques n'en ont pas et
        reçoivent ``'NO_SCAFFOLD'`` ; un SMILES illisible reçoit
        ``'INVALID'``. Ces deux groupes sont traités comme des scaffolds
        comme les autres : ils restent donc d'un seul côté de la frontière,
        ce qui est le comportement voulu (les acycliques forment une famille
        à part entière).
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 'INVALID'
        sc = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=inclure_chiralite
        )
        return sc if sc else 'NO_SCAFFOLD'
    except Exception:
        return 'INVALID'


def grouper_par_scaffold(smiles: list[str],
                         inclure_chiralite: bool = False) -> dict[str, list[int]]:
    """
    {scaffold: [indices des molécules qui le partagent]}.

    L'ordre des indices dans chaque groupe suit l'ordre d'entrée.
    """
    groupes: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groupes[scaffold_de_smiles(s, inclure_chiralite)].append(i)
    return dict(groupes)


# ---------------------------------------------------------------------------
# Découpages
# ---------------------------------------------------------------------------

def split_random(n: int, train_ratio: float, val_ratio: float,
                 seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split aléatoire, identique à ``creer_dataloaders``.

    ``torch.utils.data.random_split`` tire une ``torch.randperm(n)`` avec le
    générateur fourni puis découpe dans cet ordre ; on reproduit la même
    permutation, pour que les résultats restent comparables à ceux déjà
    enregistrés dans ``results/``.
    """
    import torch

    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    return (perm[:n_train],
            perm[n_train:n_train + n_val],
            perm[n_train + n_val:])


def split_scaffold(
    smiles: list[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    melanger: bool = True,
    inclure_chiralite: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split par scaffold de Bemis-Murcko : aucun squelette n'est à cheval.

    Les groupes sont parcourus et versés entiers dans train, puis val, puis
    test, en passant au compartiment suivant dès qu'il est plein. Un groupe
    plus gros que la place restante déborde donc le quota : les tailles
    obtenues sont approximatives, c'est inhérent au procédé.

    Args:
        smiles            : Les molécules, dans l'ordre du dataset.
        train_ratio       : Fraction visée pour le train.
        val_ratio         : Fraction visée pour la validation.
        seed              : Graine du mélange des groupes.
        melanger          : True → variante « balanced » (dépend de la
                            graine). False → groupes du plus gros au plus
                            petit, déterministe, graine ignorée.
        inclure_chiralite : Distinguer les stéréoisomères dans le scaffold.

    Returns:
        (indices_train, indices_val, indices_test).
    """
    n = len(smiles)
    groupes = list(grouper_par_scaffold(smiles, inclure_chiralite).values())

    if melanger:
        # On mélange les groupes, pas les molécules : la contrainte « un
        # scaffold d'un seul côté » tient quelle que soit la graine.
        rng = np.random.default_rng(seed)
        rng.shuffle(groupes)
    else:
        groupes.sort(key=len, reverse=True)

    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for groupe in groupes:
        if len(train) + len(groupe) <= n_train:
            train.extend(groupe)
        elif len(val) + len(groupe) <= n_val:
            val.extend(groupe)
        else:
            test.extend(groupe)

    return (np.asarray(sorted(train), dtype=np.int64),
            np.asarray(sorted(val), dtype=np.int64),
            np.asarray(sorted(test), dtype=np.int64))


def creer_split(
    type_split: str,
    smiles: list[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    inclure_chiralite: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Point d'entrée unique pour tous les scripts d'évaluation.

    Args:
        type_split : 'random', 'scaffold' ou 'scaffold_tri'.
        smiles     : Les molécules (ignorées pour 'random', qui n'a besoin
                     que de leur nombre).

    Returns:
        (indices_train, indices_val, indices_test).

    Raises:
        ValueError: Type de split inconnu.
    """
    if type_split == 'random':
        return split_random(len(smiles), train_ratio, val_ratio, seed)
    if type_split == 'scaffold':
        return split_scaffold(smiles, train_ratio, val_ratio, seed,
                              melanger=True, inclure_chiralite=inclure_chiralite)
    if type_split == 'scaffold_tri':
        return split_scaffold(smiles, train_ratio, val_ratio, seed,
                              melanger=False, inclure_chiralite=inclure_chiralite)
    raise ValueError(
        f"Type de split inconnu : {type_split!r} (parmi {TYPES_SPLIT})"
    )


# ---------------------------------------------------------------------------
# Diagnostic
# ---------------------------------------------------------------------------

def resumer_split(smiles: list[str], idx_train, idx_val, idx_test,
                  inclure_chiralite: bool = False) -> dict:
    """
    Chiffres à rapporter dans le mémoire pour justifier le découpage.

    Returns:
        Tailles, nombre de scaffolds par compartiment, nombre de scaffolds
        partagés entre train et test (0 attendu pour un split scaffold), et
        la fraction du test dont le scaffold est absent du train — qui vaut
        1.0 pour un split scaffold et bien moins pour un split aléatoire.
    """
    sc = [scaffold_de_smiles(s, inclure_chiralite) for s in smiles]
    sc_train = {sc[i] for i in idx_train}
    sc_val = {sc[i] for i in idx_val}
    sc_test = {sc[i] for i in idx_test}
    inedits = sum(1 for i in idx_test if sc[i] not in sc_train)

    return {
        'n_train'            : int(len(idx_train)),
        'n_val'              : int(len(idx_val)),
        'n_test'             : int(len(idx_test)),
        'scaffolds_total'    : len(set(sc)),
        'scaffolds_train'    : len(sc_train),
        'scaffolds_val'      : len(sc_val),
        'scaffolds_test'     : len(sc_test),
        'scaffolds_partages_train_test': len(sc_train & sc_test),
        'fraction_test_scaffold_inedit': (
            round(inedits / len(idx_test), 4) if len(idx_test) else 0.0
        ),
    }
