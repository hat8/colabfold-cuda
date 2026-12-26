"""The oracle for grad/boltz2sym.h: Boltz-2's OWN symmetry correction (boltz 2.2.1, boltz/data/mol.py) on the case
test-boltz2sym writes - get_chain_symmetries for the chain swaps (on a structure and crop laid out as boltz lays them),
the residue swaps from boltz's own const.ref_symmetries and const.ref_atoms (by atom name, into this layout), the
ligand swaps from the case's own alternatives (the same input both sides: boltz reads its from its CCD pickles), and
minimum_lddt_symmetry_coords choosing among them - against the truth the C++ chose, which must be the same atoms.

    ~/venv_boltz/bin/python grad/boltz2_sym_oracle.py <case dir>
"""
import os
import sys

from _nan_guard import worst_of

import numpy as np
import torch

from boltz.data import const
from boltz.data.mol import get_chain_symmetries, minimum_lddt_symmetry_coords

D = sys.argv[1]
rd = lambda path: np.fromfile(path, dtype=np.float64)
n, dense = (int(v) for v in rd(f"{D}/dims.bin"))
tok = rd(f"{D}/tok.bin").reshape(n, 5)
asym, ent, ri, lig = tok[:, 0].astype(int), tok[:, 1].astype(int), tok[:, 2].astype(int), tok[:, 3] > 0
names = [l.rstrip("\n") for l in open(f"{D}/names.txt")]
names = ["" if s == "-" else s for s in names]
xt, gm = rd(f"{D}/xt.bin").reshape(-1, 3), rd(f"{D}/gm.bin")
perms = {}
for line in open(f"{D}/perms.txt"):
    head, *alts = line.split("|")
    a, r = (int(v) for v in head.split())
    perms[(a, r)] = [alt.split() for alt in alts]

# the entry as boltz lays it out: its atoms in token order (a token's existing slots), its chains in order
slots = [i for i in range(n * dense) if names[i]]
atom_of_slot = {s: k for k, s in enumerate(slots)}
tok_first = [min([atom_of_slot[t * dense + s] for s in range(dense) if names[t * dense + s]]) for t in range(n)]
tok_num = [sum(1 for s in range(dense) if names[t * dense + s]) for t in range(n)]
chain_ids = list(dict.fromkeys(asym))


class Obj:
    pass


structure = Obj()
structure.chains = np.zeros(len(chain_ids), dtype=[("asym_id", int), ("entity_id", int), ("atom_idx", int), ("atom_num", int), ("mol_type", int)])
for ci, a in enumerate(chain_ids):
    ts = [t for t in range(n) if asym[t] == a]
    structure.chains[ci] = (a, ent[ts[0]], tok_first[ts[0]], sum(tok_num[t] for t in ts), 3 if lig[ts[0]] else 0)
structure.atoms = np.zeros(len(slots), dtype=[("is_present", bool), ("coords", np.float32, 3)])
structure.atoms["is_present"] = gm[slots] > 0
structure.atoms["coords"] = xt[slots]
structure.bonds = np.zeros(0, dtype=[("chain_1", int), ("chain_2", int), ("res_1", int), ("res_2", int), ("atom_1", int), ("atom_2", int)])

worst = 0
for crop in sorted(c for c in os.listdir(D) if c.startswith("crop")):
    C = f"{D}/{crop}"
    keep = rd(f"{C}/keep.bin").astype(int)
    m = len(keep)
    standard = [l.strip() for l in open(f"{C}/standard.txt")]
    cropped = Obj()
    cropped.structure = structure
    cropped.tokens = np.zeros(m, dtype=[("asym_id", int), ("atom_idx", int), ("atom_num", int)])
    for k, t in enumerate(keep):
        cropped.tokens[k] = (asym[t], tok_first[t], tok_num[t])
    feats = get_chain_symmetries(cropped)
    # the crop's atoms in order; each token's names, for the residue and ligand swaps
    crop_slots = [t * dense + s for t in keep for s in range(dense) if names[t * dense + s]]
    start = np.cumsum([0] + [tok_num[t] for t in keep])
    amino = []
    for k, t in enumerate(keep):
        res = standard[k]
        syms = const.ref_symmetries.get(res, []) if res != "-" else []
        if not syms:
            continue
        here = {names[crop_slots[i]]: i for i in range(start[k], start[k + 1])}
        ref = const.ref_atoms[res]
        amino.append([[(here[ref[i]], here[ref[j]]) for i, j in sym] for sym in syms])
    ligand, seen = [], set()
    for k, t in enumerate(keep):
        mol = (asym[t], ri[t])
        if standard[k] != "-" or mol in seen or mol not in perms:
            continue
        seen.add(mol)
        here = {names[crop_slots[i]]: i for k2, t2 in enumerate(keep) if (asym[t2], ri[t2]) == mol for i in range(start[k2], start[k2 + 1])}
        nms = perms[mol]
        cols = [q for q in range(len(nms[0])) if all(nm[q] in here for nm in nms)]
        ligand.append([[(here[nms[0][q]], here[nm[q]]) for q in cols] for nm in nms])
    local = [k * dense + s for k, t in enumerate(keep) for s in range(dense) if names[t * dense + s]]   # (the crop's layout)
    xp = rd(f"{C}/xp.bin").reshape(-1, 3)[local]
    batch = {
        "all_coords": feats["all_coords"][None],
        "all_resolved_mask": feats["all_resolved_mask"][None],
        "crop_to_all_atom_map": feats["crop_to_all_atom_map"][None],
        "chain_swaps": [feats["chain_swaps"]],
        "amino_acids_symmetries": [amino],
        "ligand_symmetries": [ligand],
    }
    true_coords, true_mask = minimum_lddt_symmetry_coords(torch.tensor(xp, dtype=torch.float32)[None], batch, 0)
    theirs, theirs_m = true_coords[0].double().numpy(), true_mask[0].numpy().astype(float)
    ours, ours_m = rd(f"{C}/ours_xt.bin").reshape(-1, 3)[local], rd(f"{C}/ours_gm.bin")[local]
    # (boltz's all_coords are float32: the same atoms read to float32's rounding)
    e = float(np.abs(ours - theirs).max())
    swapped = int((np.abs(ours - xt[crop_slots]).max(1) > 1e-3).sum())
    print(f"{crop}: {m} tokens, {len(feats['chain_swaps'])} chain combinations, {len(amino)} residue and {len(ligand)} "
          f"ligand groups; {swapped} of {len(crop_slots)} atoms take another's truth; against boltz: coordinates {e:.1e}, "
          f"resolved mask {'same' if np.array_equal(ours_m, theirs_m) else 'DIFFERS'}")
    worst = worst_of(worst, e if np.array_equal(ours_m, theirs_m) else worst_of(e, 1.0))
print(f"worst {worst:.1e}  {'PASS' if worst < 1e-5 else 'FAIL'}")
sys.exit(0 if worst < 1e-5 else 1)
