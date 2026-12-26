"""Protenix's own losses on test-of3loss's case: protenix/model/loss.py (bytedance/Protenix) imported and called - not a
transcription - with autograd for every gradient, against grad/of3loss.h's values and gradients, which train-protenix
uses for Protenix's recipe (recipe_protenix.h). Each loss's atom selections are Protenix's own too: the representative
atoms (distogram and PDE: CB, CA for glycine, C4 / C2, C1' for an unknown nucleotide, every atom of a non-standard
residue or ligand; pLDDT's m: CA / C1' of standard polymer residues) from its own AddAtomArrayAnnot on a biotite
AtomArray built from the case.

    PYTHONPATH=<Protenix checkout> ~/venv_protenix/bin/python grad/protenix_loss_reference.py <case dir>

The diffusion terms are the case's with OpenFold3's bond term off (dx0, values0): Protenix's base training weighs the
bond term zero, and its fine-tuning stages turn on its OWN bond loss and, in the last, its own PAE - both compared here
against pxloss.h's (test-of3loss --bonds=): BondLoss.sparse_forward over the case's ligand-polymer bonds, and PAELoss
over the frames Protenix's own Featurizer.get_token_frame builds from the case's reference conformer.
"""
import sys

from _nan_guard import worst_of

import biotite.structure as struc
import numpy as np
import torch

from protenix.data.constants import STD_RESIDUES, get_all_elems
from protenix.data.core.featurizer import Featurizer
from protenix.data.core.parser import AddAtomArrayAnnot
from protenix.data.tokenizer import AtomArrayTokenizer
from protenix.model.loss import (BondLoss, DistogramLoss, ExperimentallyResolvedLoss, MSELoss, PAELoss, PDELoss, PLDDTLoss,
                                 SmoothLDDTLoss, compute_lddt_mask)

torch.set_default_dtype(torch.float64)
D = sys.argv[1]
rd = lambda name: np.fromfile(f"{D}/{name}.bin", dtype=np.float64)
vals, vals0 = rd("values"), rd("values0")
n, dense = int(vals[10]), int(vals[11])
sigma = vals[9]
exists = rd("exists").astype(bool).reshape(n, dense)
names_raw = rd("names").reshape(n, dense, 4).astype(int)
tok = rd("tok").reshape(n, 7)
is_dna, is_rna, is_lig, is_mod = (tok[:, k] > 0 for k in range(4))
aatype = tok[:, 5].astype(int)
AF3_NAMES = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
             "THR", "TRP", "TYR", "VAL", "UNK", "GAP", "A", "G", "C", "U", "DA", "DG", "DC", "DT", "N"]

# ---- the flat layout: every existing slot, token by token
slots = [t * dense + k for t in range(n) for k in range(dense) if exists[t, k]]
tok_of = np.array([s // dense for s in slots])
A = len(slots)
flat = lambda v, w: v.reshape(n * dense, w)[slots]

# the atoms as Protenix's parser has them: a standard residue by its name, a modified residue or ligand by none
# (each of its atoms its own token)
arr = struc.AtomArray(A)
res_name, mol_type, atom_name = [], [], []
for s in slots:
    t, k = divmod(s, dense)
    atom_name.append("".join(chr(c + 32) for c in names_raw[t, k] if c > 0))
    mt = "dna" if is_dna[t] else "rna" if is_rna[t] else "ligand" if is_lig[t] else "protein"
    rn = AF3_NAMES[aatype[t]]
    if rn == "N" and is_dna[t]: rn = "DN"
    if is_lig[t] or is_mod[t]: rn = "LIG" if is_lig[t] else "MOD"
    assert rn in ("LIG", "MOD") or rn in STD_RESIDUES, rn
    res_name.append(rn); mol_type.append(mt)
arr.res_name = np.array(res_name); arr.atom_name = np.array(atom_name)
arr.res_id = tok_of + 1; arr.chain_id = np.array([str(int(tok[t, 4])) for t in tok_of])
arr.set_annotation("mol_type", np.array(mol_type))
arr = AddAtomArrayAnnot.add_centre_atom_mask(arr)
arr = AddAtomArrayAnnot.add_distogram_rep_atom_mask(arr)
arr = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(arr)
rep = torch.tensor(arr.distogram_rep_atom_mask)
assert int(rep.sum()) == n, f"{int(rep.sum())} distogram atoms for {n} tokens"

T = lambda v: torch.tensor(np.asarray(v, dtype=np.float64))
x = T(flat(rd("x"), 3)); xt = T(flat(rd("xt"), 3)); gm = T(flat(rd("gm"), 1)[:, 0])
atom_dna, atom_rna, atom_lig = (T(v[tok_of].astype(float)) for v in (is_dna, is_rna, is_lig))
EPS = 1e-6     # (configs_base.py's, every loss)

worst = 0.0
def check(what, mine, ref, bar):
    global worst
    e = abs(mine - ref) / max(abs(ref), 1e-12); worst = worst_of(worst, e / bar)
    print(f"  {what:22s} C++ {mine:.10f}  Protenix {ref:.10f}  rel {e:.2e}")
def grad_check(what, mine, ref, bar):
    global worst
    e = float(np.sqrt(np.sum((mine - ref) ** 2) / max(np.sum(ref ** 2), 1e-300))); worst = worst_of(worst, e / bar)
    print(f"  {what:22s} gradient relRMS {e:.2e}")

# ---- diffusion: 4 (w(sigma) mse + smooth LDDT), as ProtenixLoss weighs them (alpha_diffusion 4, smooth_lddt 1)
xv = x.clone().requires_grad_(True)
wt = (sigma ** 2 + 16 ** 2) / (sigma * 16) ** 2
mse = MSELoss(weight_mse=1 / 3, weight_dna=5.0, weight_rna=5.0, weight_ligand=10.0, eps=EPS)(
    pred_coordinate=xv[None], true_coordinate=xt, coordinate_mask=gm, is_dna=atom_dna, is_rna=atom_rna, is_ligand=atom_lig,
    per_sample_scale=T([wt]))
tdist = torch.cdist(xt, xt) * (gm[:, None] * gm[None, :])
lddt_mask = compute_lddt_mask(true_distance=tdist, distance_mask=gm[:, None] * gm[None, :],
                              is_nucleotide=(atom_dna + atom_rna).bool(), is_nucleotide_threshold=30.0, is_not_nucleotide_threshold=15.0)
sl = SmoothLDDTLoss(eps=EPS).dense_forward(pred_coordinate=xv[None], true_coordinate=xt, lddt_mask=lddt_mask, true_distance=tdist)
total = 4 * mse + 4 * sl
total.backward()
# (Protenix aligns in float32 - weighted_rigid_align under autocast off, .to(float32) - so the mse holds to float's bar)
check("mse (x w(sigma))", 4 * wt * vals0[0], 4 * mse.item(), 1e-6)
check("smooth_lddt", vals0[1], sl.item(), 1e-9)
check("diffusion total", vals0[2], total.item(), 1e-6)
grad_check("d total / d x", flat(rd("dx0"), 3), xv.grad.numpy(), 1e-6)

# ---- distogram, pLDDT, PDE, experimentally resolved (one sample: the mini-rollout's)
lg = torch.tensor(rd("lDg").reshape(n, n, 64), requires_grad=True)
l = DistogramLoss(min_bin=2.3125, max_bin=21.6875, no_bins=64, eps=EPS)(logits=lg, true_coordinate=xt, coordinate_mask=gm, rep_atom_mask=rep)
l.backward(); check("distogram", vals[4], l.item(), 1e-6); grad_check("d distogram / d logits", rd("gDg").reshape(n, n, 64), lg.grad.numpy(), 1e-6)
lg = torch.tensor(flat(rd("lPl"), 50), requires_grad=True)
l = PLDDTLoss(min_bin=0, max_bin=1.0, no_bins=50, normalize=True, eps=EPS, is_nucleotide_threshold=30.0, is_not_nucleotide_threshold=15.0)(
    logits=lg[None], pred_coordinate=x[None], true_coordinate=xt, coordinate_mask=gm, is_nucleotide=(atom_dna + atom_rna),
    is_polymer=1 - atom_lig, rep_atom_mask=T(arr.plddt_m_rep_atom_mask.astype(float)))
l.backward(); check("plddt", vals[5], l.item(), 1e-6); grad_check("d plddt / d logits", flat(rd("gPl"), 50), lg.grad.numpy(), 1e-6)
lg = torch.tensor(rd("lPde").reshape(n, n, 64), requires_grad=True)
l = PDELoss(min_bin=0, max_bin=32, no_bins=64, eps=EPS)(logits=lg[None], pred_coordinate=x[None], true_coordinate=xt, coordinate_mask=gm, rep_atom_mask=rep)
l.backward(); check("pde", vals[6], l.item(), 1e-6); grad_check("d pde / d logits", rd("gPde").reshape(n, n, 64), lg.grad.numpy(), 1e-6)
lg = torch.tensor(flat(rd("lRs"), 2), requires_grad=True)
l = ExperimentallyResolvedLoss(eps=EPS)(logits=lg[None], coordinate_mask=gm)
l.backward(); check("resolved", vals[8], l.item(), 1e-6); grad_check("d resolved / d logits", flat(rd("gRs"), 2), lg.grad.numpy(), 1e-6)

# ---- Protenix's own bond loss (alpha_bond: its fine-tuning stages 1 and 2) and PAE (alpha_pae: stage 3)
pv = rd("pxValues")
slot_at = {s: a for a, s in enumerate(slots)}
pairs = rd("pxBonds").astype(int).reshape(-1, 2)
bm = torch.zeros(A, A)
for i, j in pairs: bm[slot_at[i], slot_at[j]] = bm[slot_at[j], slot_at[i]] = 1
xv = x.clone().requires_grad_(True)
l = BondLoss(eps=EPS).sparse_forward(pred_coordinate=xv[None], true_coordinate=xt, distance_mask=gm[:, None] * gm[None, :],
                                     bond_mask=bm, per_sample_scale=T([wt]))
l.backward()
print(f"  ({len(pairs)} ligand-polymer bonds)")
check("bond (x w(sigma))", pv[1], l.item(), 1e-9); grad_check("d bond / d x", flat(rd("gPxBond"), 3), xv.grad.numpy(), 1e-9)
# (the frames: Protenix's tokenizer on the case's atoms, its get_token_frame on the case's reference conformer)
arr.element = np.array([get_all_elems()[z - 1] for z in flat(np.fromfile(f"{D}/element.bin", dtype=np.float64), 1)[:, 0].astype(int)])
arr.set_annotation("ref_space_uid", flat(np.fromfile(f"{D}/uid.bin", dtype=np.float64), 1)[:, 0].astype(int))
ref_pos = flat(rd("refPos"), 3); ref_mask = flat(rd("refMask"), 1)[:, 0]
tokens = AtomArrayTokenizer(arr).get_token_array()
assert len(tokens) == n, f"{len(tokens)} Protenix tokens for {n}"
tokens = Featurizer.get_token_frame(tokens, arr, ref_pos, ref_mask)
has = torch.tensor(np.array(tokens.get_annotation("has_frame"), dtype=bool))
fai = torch.tensor(np.array(tokens.get_annotation("frame_atom_index"), dtype=np.int64))
print(f"  ({int(has.sum())} of {n} tokens framed; pxloss.h {int(pv[3])})")
lg = torch.tensor(rd("lPae").reshape(n, n, 64), requires_grad=True)
l = PAELoss(min_bin=0, max_bin=32, no_bins=64, eps=EPS)(logits=lg[None], pred_coordinate=x[None], true_coordinate=xt, coordinate_mask=gm,
                                                       frame_atom_index=fai, rep_atom_mask=T(arr.centre_atom_mask.astype(float)), has_frame=has)
l.backward()
check("pae", pv[2], l.item(), 1e-6); grad_check("d pae / d logits", rd("gPxPae").reshape(n, n, 64), lg.grad.numpy(), 1e-6)
if int(has.sum()) != int(pv[3]): print("  the framed tokens differ"); worst = worst_of(worst, 2)
ok = worst < 1
print(f"worst {worst:.2e} of each bar  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
