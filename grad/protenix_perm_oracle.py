"""The oracle for grad/protenixperm.h: Protenix's OWN training-time truth permutation (bytedance/Protenix,
protenix/utils/permutation: chain_permutation.run, then atom_permutation.run, as
SymmetricPermutation.permute_label_to_match_mini_rollout calls them with configs_base.py's perm_configs) on the cases
test-protenixperm writes - against the truth the C++ chose, which must be the same atoms.

Built from Protenix's own pieces wherever it has them: the label (Featurizer.get_gt_full_complex_features, on biotite
AtomArrays laid out as the case's), the atom permutation list (AddAtomArrayAnnot.add_res_perm from Protenix's CCD,
then Featurizer.get_atom_permutation_list's fixed-atom filter over the crop's inter-residue bonds) - checked to be the
same namings the C++ was handed - and random.choice replayed with the anchor the C++ drew.

    PYTHONPATH=~/beta/protenix-src ~/venv_protenix/bin/python grad/protenix_perm_oracle.py <case dir>
"""
import os
import sys

from _nan_guard import worst_of

import biotite.structure as struc
import numpy as np
import torch

from configs.configs_base import perm_configs
from protenix.data.core.featurizer import Featurizer
from protenix.data.core.parser import AddAtomArrayAnnot
from protenix.utils.permutation import atom_permutation, chain_permutation
from protenix.utils.permutation.chain_permutation import heuristic

D = sys.argv[1]
rd = lambda path: np.fromfile(path, dtype=np.float64)
n, dense = (int(v) for v in rd(f"{D}/dims.bin"))
tok = rd(f"{D}/tok.bin").reshape(n, 9)
asym, ent, ri, lig, dna, rna, aat, moltok, csl = (tok[:, i].astype(int) for i in range(9))
names = [l.rstrip("\n") for l in open(f"{D}/names.txt")]
names = ["" if s == "-" else s for s in names]
xt, gm = rd(f"{D}/xt.bin").reshape(-1, 3), rd(f"{D}/gm.bin")
perms_in = {}
for line in open(f"{D}/perms.txt"):
    head, *alts = line.split("|")
    a, r = (int(v) for v in head.split())
    perms_in[(a, r)] = [alt.split() for alt in alts]

PROTEIN = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL UNK".split()
NUC = {21: "A", 22: "G", 23: "C", 24: "U", 26: "DA", 27: "DG", 28: "DC", 29: "DT"}   # (the featuriser's restype order)


def res_name(t):
    if lig[t]:
        return "GOL"   # (the job's only ligand)
    if dna[t] or rna[t]:
        return NUC[aat[t]]
    return PROTEIN[aat[t]]


# the entry's atoms, in token then slot order (the trainer's dense layout's existing slots)
slots = [i for i in range(n * dense) if names[i]]
slot_tok = np.array([s // dense for s in slots])
chain_letter = {a: chr(ord("A") + k) for k, a in enumerate(dict.fromkeys(asym))}


def atom_array(sel):
    """An AtomArray over entry slots `sel` (Protenix's annotations: mol_id = the chain, entity_mol_id = the entity,
    mol_atom_index = the atom's index in its chain, centre_atom_mask = the token's centre)"""
    arr = struc.AtomArray(len(sel))
    toks = np.array([s // dense for s in sel])
    arr.coord = xt[sel].astype(np.float32)
    arr.chain_id = np.array([chain_letter[asym[t]] for t in toks])
    arr.res_id = ri[toks]
    arr.res_name = np.array([res_name(t) for t in toks])
    arr.atom_name = np.array([names[s] for s in sel])
    arr.hetero = lig[toks] > 0
    arr.set_annotation("is_resolved", gm[sel] > 0)
    arr.set_annotation("mol_id", asym[toks])
    arr.set_annotation("entity_mol_id", ent[toks])
    arr.set_annotation("mol_atom_index", np.array([mol_index[s] for s in sel]))
    arr.set_annotation("centre_atom_mask", np.array([s - (s // dense) * dense == csl[s // dense] for s in sel]))
    arr.set_annotation("is_ligand", lig[toks] > 0)
    return arr


mol_index, count = {}, {}
for s in slots:
    a = asym[s // dense]
    mol_index[s] = count.get(a, 0)
    count[a] = mol_index[s] + 1
full = atom_array(slots)
cfg = perm_configs["chain_permutation"]["configs"]

worst, failures = 0.0, 0
for case in sorted((c for c in os.listdir(D) if c.startswith("case")), key=lambda c: int(c[4:])):
    C = f"{D}/{case}"
    keep = rd(f"{C}/keep.bin").astype(int)
    ours_txt = dict(l.rstrip("\n").split(" ", 1) if " " in l else (l.strip(), "") for l in open(f"{C}/ours.txt"))
    spatial = ours_txt["spatial"].strip() == "1"
    anchor = int(ours_txt["anchor"])
    cand_ours = [int(v) for v in ours_txt.get("candidates", "").split()]
    crop_slots = [t * dense + s for t in keep for s in range(dense) if names[t * dense + s]]
    local = [k * dense + s for k, t in enumerate(keep) for s in range(dense) if names[t * dense + s]]   # (the crop's layout)
    crop = atom_array(crop_slots)
    # the crop's inter-residue bonds (the polymer links between consecutive residues both in the crop) and its
    # reference spaces; Protenix's permutation list from its CCD, filtered as its featuriser filters it
    idx = {(crop.chain_id[i], crop.res_id[i], crop.atom_name[i]): i for i in range(len(crop))}
    bonds = []
    for i in range(len(crop)):
        if crop.is_ligand[i]:
            continue
        key = (crop.chain_id[i], crop.res_id[i] + 1)
        if crop.atom_name[i] == "C" and (*key, "N") in idx:
            bonds.append((i, idx[(*key, "N")], 1))
        if crop.atom_name[i] == "O3'" and (*key, "P") in idx:
            bonds.append((i, idx[(*key, "P")], 1))
    crop.bonds = struc.BondList(len(crop), np.array(bonds, dtype=np.int64).reshape(-1, 3))
    uid = {}
    crop.set_annotation("ref_space_uid", np.array([uid.setdefault((crop.chain_id[i], crop.res_id[i]), len(uid)) for i in range(len(crop))]))
    crop = AddAtomArrayAnnot.add_ref_info_and_res_perm(crop)
    F = object.__new__(Featurizer)
    F.cropped_atom_array = crop
    atom_perm_list = F.get_atom_permutation_list()
    # the same namings as the C++'s (as sets of permutations of each residue's atoms)?
    mismatch = []
    starts = np.flatnonzero(np.r_[True, crop.ref_space_uid[1:] != crop.ref_space_uid[:-1], True])
    for lo, hi in zip(starts[:-1], starts[1:]):
        theirs = {tuple(c) for c in np.array(atom_perm_list[lo:hi]).T.tolist()}
        t0 = keep[np.searchsorted(np.cumsum([sum(1 for s in range(dense) if names[t * dense + s]) for t in keep]), lo, side="right")]
        nm = list(crop.atom_name[lo:hi])
        ours = {tuple(range(hi - lo))}
        for alt in perms_in.get((asym[t0], ri[t0]), [])[1:]:
            base = perms_in[(asym[t0], ri[t0])][0]
            p = list(range(hi - lo)); ok = True
            for b, q in zip(base, alt):
                if b in nm:
                    if q not in nm: ok = False; break
                    p[nm.index(b)] = nm.index(q)
            if ok:
                ours.add(tuple(p))
        if theirs != ours:
            mismatch.append(f"{crop.res_name[lo]}{crop.res_id[lo]}{crop.chain_id[lo]}: Protenix {len(theirs)}, ours {len(ours)}")
    label_full, _ = Featurizer.get_gt_full_complex_features(atom_array=full, cropped_atom_array=crop, get_cropped_asym_only=spatial)
    pred = torch.tensor(rd(f"{C}/xp.bin").reshape(-1, 3)[local], dtype=torch.float32)
    feats = {k: torch.tensor(np.asarray(crop.get_annotation(a)).astype(np.int64)) for k, a in
             [("mol_id", "mol_id"), ("entity_mol_id", "entity_mol_id"), ("mol_atom_index", "mol_atom_index"),
              ("pae_rep_atom_mask", "centre_atom_mask"), ("ref_space_uid", "ref_space_uid")]}
    feats["is_ligand"] = torch.tensor(crop.is_ligand)
    feats["atom_perm_list"] = atom_perm_list
    # random.choice replayed: the anchor the C++ drew, from the same candidates
    seen = []

    def replay(seq):
        seq = list(seq); seen.append(seq)
        assert anchor in seq, (anchor, seq)
        return anchor

    heuristic.random.choice = replay
    label = {"coordinate": torch.tensor(crop.coord), "coordinate_mask": torch.tensor(crop.is_resolved.astype(np.int64))}
    permuted, chain_log, _, idx_label = chain_permutation.run(pred, feats, label_full, permute_label=True, **cfg)
    label.update(permuted)
    permuted, atom_log, _ = atom_permutation.run(pred_coord=pred, true_coord=label["coordinate"], true_coord_mask=label["coordinate_mask"],
                                                 ref_space_uid=feats["ref_space_uid"], atom_perm_list=atom_perm_list, permute_label=True,
                                                 global_align_wo_symmetric_atom=perm_configs["atom_permutation"]["global_align_wo_symmetric_atom"])
    label.update(permuted)
    theirs, theirs_m = label["coordinate"].double().numpy(), label["coordinate_mask"].numpy().astype(float)
    ours, ours_m = rd(f"{C}/ours_xt.bin").reshape(-1, 3)[local], rd(f"{C}/ours_gm.bin")[local]
    e = float(np.abs(ours - theirs).max())
    same_mask = np.array_equal(ours_m, theirs_m)
    cand_ok = not seen or seen[0] == cand_ours
    swapped = int((np.abs(ours - xt[crop_slots]).max(1) > 1e-3).sum())
    ok = e < 1e-5 and same_mask and cand_ok and not mismatch
    failures += not ok
    worst = worst_of(worst, e if same_mask else worst_of(e, 1.0))
    path = ("no symmetric chains" if not chain_log.get("has_sym_chain", True) else
            "chain permutation failed (the identity)" if not chain_log else
            "better, permuted" if chain_log.get("algo:better_permute") else
            "worse, reverted" if chain_log.get("algo:worse_permute") else
            "equivalent, reverted" if chain_log.get("algo:equivalent_permute") else "the identity")
    print(f"{case} ({ours_txt['label'].strip()}): {len(keep)} tokens; chains: {path}, anchor among {seen[0] if seen else '-'}; "
          f"atoms: {int(atom_log.get('N_res_permuted', 0))} of {atom_log.get('N_res_with_symmetry', 0)} renamed; "
          f"{swapped} of {len(crop_slots)} atoms take another's truth; against Protenix: coordinates {e:.1e}, mask "
          f"{'same' if same_mask else 'DIFFERS'}{'' if cand_ok else ', anchor candidates DIFFER ' + str(cand_ours)}"
          f"{'' if not mismatch else ', namings DIFFER: ' + '; '.join(mismatch)}")
print(f"worst {worst:.1e}, {failures} failing  {'PASS' if failures == 0 else 'FAIL'}")
sys.exit(0 if failures == 0 else 1)
