"""RoseTTAFold3's own losses on test-of3loss's case: models/rf3/src/rf3/loss/af3_losses.py (RosettaCommons foundry)
imported and called - not a transcription - with autograd for every gradient, against grad/rf3loss.h's and of3loss.h's
(rf3Lddt) values and gradients, which train-rf3 uses for RF3's recipe (recipe_rf3.h).

    ~/venv_rf3/bin/python grad/rf3_loss_reference.py <case dir>     (foundry and atomworks installed there)

  - DiffusionLoss as RF3's training config builds it (trainer/loss/losses/diffusion_loss.yaml: weight 4, sigma_data 16,
    alpha_dna 5, alpha_rna 5, alpha_ligand 10, edm_lambda true, se3_invariant_loss true, no clamp): 4 x (w(sigma) mse
    + smooth LDDT), one sample at the case's sigma
  - distogram_loss: 65 classes, over the case's representative atoms
  - the noise start (rf3::noiseStart): atomworks' place_unresolved_token_atoms_on_token_representative_atom and
    place_unresolved_token_on_closest_resolved_token_in_sequence on the case's atoms, whole tokens and a chain out
  - ConfidenceLoss (confidence_loss.yaml: pLDDT 50, PAE and PDE 64 to 32, resolved 2), the frames ours put in its form
  - calc_chiral_grads_flat_impl, the denoiser's chirality term, on the case's prediction and truth
  - SubunitSymmetryResolution then ResidueSymmetryResolution on a prediction with the heme's copies and some residues'
    symmetric atoms swapped, the same automorphism groups to both
"""
import os
import sys

from _nan_guard import worst_of

import numpy as np
import torch
from rf3.loss.af3_losses import DiffusionLoss, distogram_loss

torch.set_default_dtype(torch.float64)
D = sys.argv[1]
rd = lambda name: np.fromfile(f"{D}/{name}.bin", dtype=np.float64)
vals, rv = rd("values"), rd("rf3Values")
n, dense = int(vals[10]), int(vals[11])
sigma = vals[9]
exists = rd("exists").astype(bool).reshape(n, dense)
tok = rd("tok").reshape(n, 7)
slots = [t * dense + k for t in range(n) for k in range(dense) if exists[t, k]]
tok_of = torch.tensor([s // dense for s in slots])
flat = lambda v, w: v.reshape(n * dense, w)[slots]
T = lambda v: torch.tensor(np.asarray(v, dtype=np.float64))
x = T(flat(rd("x"), 3)); xt = T(flat(rd("xt"), 3)); gm = T(flat(rd("gm"), 1)[:, 0]) > 0

worst = 0.0
def check(what, mine, ref, bar):
    global worst
    e = abs(mine - ref) / max(abs(ref), 1e-12); worst = worst_of(worst, e / bar)
    print(f"  {what:22s} C++ {mine:.10f}  RF3 {ref:.10f}  rel {e:.2e}")
def grad_check(what, mine, ref, bar):
    global worst
    e = float(np.sqrt(np.sum((mine - ref) ** 2) / max(np.sum(ref ** 2), 1e-300))); worst = worst_of(worst, e / bar)
    print(f"  {what:22s} gradient relRMS {e:.2e}")

# ---- the diffusion loss
loss = DiffusionLoss(weight=4.0, sigma_data=16.0, alpha_dna=5.0, alpha_rna=5.0, alpha_ligand=10.0, edm_lambda=True,
                     se3_invariant_loss=True, clamp_diffusion_loss=False)
xv = x.clone()[None].requires_grad_(True)
f = {"is_dna": torch.tensor(tok[:, 0] > 0), "is_rna": torch.tensor(tok[:, 1] > 0), "is_ligand": torch.tensor(tok[:, 2] > 0),
     "atom_to_token_map": tok_of}
total, parts = loss({"f": f, "t": T([sigma])}, {"X_L": xv}, {"X_gt_L": xt[None], "crd_mask_L": gm[None]})
total.backward()
check("smooth LDDT", rv[1], float(parts["smoothed_lddt_loss"]), 1e-9)
check("diffusion total", rv[2], total.item(), 1e-6)
grad_check("d total / d x", flat(rd("dxRf3"), 3), xv.grad[0].numpy(), 1e-6)

# ---- the distogram
rep = flat(rd("rep"), 1)[:, 0] > 0
order = np.argsort(np.array(slots)[rep])      # (one representative a token, in token order)
xr = xt[torch.tensor(rep)][order]; mr = gm[torch.tensor(rep)][order]
assert len(xr) == n, f"{len(xr)} representative atoms for {n} tokens"
lg = torch.tensor(rd("lD65").reshape(n, n, 65), requires_grad=True)
l = distogram_loss(lg, xr, mr, torch.nn.CrossEntropyLoss(reduction="none"))
l.backward()
check("distogram (65)", rv[3], l.item(), 1e-9); grad_check("d distogram / d logits", rd("gD65").reshape(n, n, 65), lg.grad.numpy(), 1e-9)

# ---- the noise start: atomworks' own placement functions on the case's atoms (featurize_unresolved_residues.py)
import biotite.structure as struc
from atomworks.ml.transforms.featurize_unresolved_residues import (
    place_unresolved_token_atoms_on_token_representative_atom, place_unresolved_token_on_closest_resolved_token_in_sequence)
AF3_NAMES = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
             "THR", "TRP", "TYR", "VAL", "UNK", "GAP", "A", "G", "C", "U", "DA", "DG", "DC", "DT", "N"]
names_raw = rd("names").reshape(n, dense, 4).astype(int)
gmS = flat(rd("gmS"), 1)[:, 0] > 0
A = len(slots)
arr = struc.AtomArray(A)
arr.atom_name = np.array(["".join(chr(c + 32) for c in names_raw[s // dense, s % dense] if c > 0) for s in slots])
atomized = (tok[:, 2] > 0) | (tok[:, 3] > 0)
arr.res_name = np.array(["LIG" if atomized[t] else AF3_NAMES[int(tok[t, 5])] for t in tok_of.numpy()])
arr.res_id = tok_of.numpy() + 1
arr.chain_id = np.array([str(int(tok[t, 4])) for t in tok_of.numpy()])
arr.set_annotation("chain_iid", arr.chain_id.copy())
arr.set_annotation("atomize", atomized[tok_of.numpy()])
arr.set_annotation("occupancy", gmS.astype(float))
c = xt.numpy().copy(); c[~gmS] = np.nan
arr.set_annotation("coord_to_be_noised", c)
arr = place_unresolved_token_atoms_on_token_representative_atom(arr, annotation_to_update="coord_to_be_noised")
arr = place_unresolved_token_on_closest_resolved_token_in_sequence(arr, annotation_to_update="coord_to_be_noised",
                                                                    annotation_to_copy="coord_to_be_noised")
ref = np.nan_to_num(arr.get_annotation("coord_to_be_noised"))
mine = flat(rd("rf3Start"), 3)
moved = int((~gmS).sum())
e = float(np.abs(mine - ref).max())
worst = worst_of(worst, e / 1e-12)
print(f"  noise start            {moved} unresolved atoms placed, worst |difference| {e:.1e}")

# ---- the crop cap: atomworks' own resize_crop_info_if_too_many_atoms on the case's crops, the atom array the noise
# start's (a token a residue, an atomised one by atom), its coordinates the truth's - NaN where unresolved
if os.path.exists(f"{D}/capCases.bin"):
    from atomworks.ml.transforms.crop import resize_crop_info_if_too_many_atoms
    cc = rd("capCases"); at_ = 1; bad = 0
    for _ in range(int(cc[0])):
        mx, centre, use_full, nk = int(cc[at_]), int(cc[at_ + 1]), bool(cc[at_ + 2]), int(cc[at_ + 3]); at_ += 4
        keep = cc[at_:at_ + nk].astype(int); at_ += nk
        no = int(cc[at_]); mine = cc[at_ + 1:at_ + 1 + no].astype(int); at_ += 1 + no
        a2 = arr.copy(); co = xt.numpy().copy()
        if not use_full: co[~gm.numpy()] = np.nan
        a2.coord = co
        tok_np = tok_of.numpy()
        info = {"crop_token_idxs": keep, "crop_atom_idxs": np.where(np.isin(tok_np, keep))[0]}
        if centre >= 0:
            cen = [i for i in np.where(tok_np == centre)[0] if atomized[centre] or a2.atom_name[i] in ("CA", "C1'")]
            info["crop_center_atom_idx"] = cen[0]
        ref = resize_crop_info_if_too_many_atoms(info, a2, mx)["crop_token_idxs"]
        same = len(ref) == len(mine) and (np.sort(ref) == mine).all()
        bad += not same
        print(f"  crop cap               {nk} tokens, {mx} atoms at most: ours {len(mine)}, atomworks' {len(ref)}  {'same' if same else 'DIFFERENT'}")
    worst = worst_of(worst, bad * 1e9)

# ---- the chirality term: RF3's own calc_chiral_grads_flat_impl (the denoiser's input, rf3chiral.cuh) on two samples -
# the case's prediction and truth at 1/16 - with the input's centres and ideal angles, in float64
import os
if os.path.exists(f"{D}/chGrad.bin"):
    from rf3.loss.loss import calc_chiral_grads_flat_impl
    pos = torch.tensor(rd("chPos").reshape(2, n * dense, 3))
    cen = torch.tensor(rd("chCentres").astype(np.int64).reshape(-1, 4)); ang = torch.tensor(rd("chAngles"))
    ref = calc_chiral_grads_flat_impl(pos.clone(), cen, ang, False).detach().nan_to_num().numpy()
    mine = rd("chGrad").reshape(2, n * dense, 3)
    worst_ch = 0.0
    for k in range(2):
        e = float(np.sqrt(np.sum((mine[k] - ref[k]) ** 2) / max(np.sum(ref[k] ** 2), 1e-300)))
        worst_ch = worst_of(worst_ch, e)
    worst = worst_of(worst, worst_ch / 1e-9)
    print(f"  chirality term         {len(cen)} centres, 2 samples, {int((np.abs(ref).sum(-1) > 0).sum())} atom rows "
          f"non-zero, relRMS {worst_ch:.2e}")

# ---- the confidence losses: RF3's own ConfidenceLoss (confidence_loss.yaml's settings) on the case's prediction, truth and
# logits, the frames ours (rf3_frames.py's atomised ones, by name the polymers') put in its own form
import os
from types import SimpleNamespace
if os.path.exists(f"{D}/rf3Conf.bin"):
    from rf3.loss.af3_confidence_loss import ConfidenceLoss
    from rf3.chemical import NHEAVY
    cv = rd("rf3Conf")
    fr = rd("rf3Frames").reshape(n, 5).astype(int)
    slot_at = {s_: a_ for a_, s_ in enumerate(slots)}
    counts = np.bincount(tok_of.numpy(), minlength=n)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    is_real = torch.zeros(n, 36, dtype=torch.bool)
    for t in range(n): is_real[t, :counts[t]] = True
    atomised = (tok[:, 2] > 0) | (tok[:, 3] > 0)
    seq = torch.tensor(np.where(atomised, 60, 0))          # (an atom's code - any above 32 - and a polymer's)
    frame_idx = torch.zeros(n, 3, dtype=torch.long)
    atom_frames = []
    for t in range(n):
        ca = slot_at[fr[t, 4]]
        if atomised[t]:
            frame_idx[t, 1] = ca
            if fr[t, 0]:
                toks = [int(tok_of[slot_at[fr[t, 1 + k]]]) for k in range(3)]
                atom_frames.append([[tk - t, 1] for tk in toks])
            else:
                atom_frames.append([[0, 1]] * 3)
        else:
            frame_idx[t] = torch.tensor([slot_at[fr[t, 1 + k]] for k in range(3)])
    rep_idx = torch.tensor([slot_at[s_] for s_ in np.array(slots)[rep]])[np.argsort(np.array(slots)[rep])]
    def dense_to_I(v, K):   # (our dense per-atom logits into its [I, NHEAVY, K], a token's atoms in order)
        out = torch.zeros(n, NHEAVY, K)
        vv = flat(v, K)
        for a_ in range(A): out[tok_of[a_], a_ - first[tok_of[a_]]] = torch.tensor(vv[a_])
        return out
    lpl = dense_to_I(rd("lPl50"), 50).requires_grad_(True)
    lrs = dense_to_I(rd("lRs2"), 2).requires_grad_(True)
    lpd = torch.tensor(rd("lPde64").reshape(n, n, 64), requires_grad=True)
    lpa = torch.tensor(rd("lPae64").reshape(n, n, 64), requires_grad=True)
    cl = ConfidenceLoss(plddt=SimpleNamespace(weight=1.0, n_bins=50, max_value=1.0), pae=SimpleNamespace(weight=1.0, n_bins=64, max_value=32),
                        pde=SimpleNamespace(weight=1.0, n_bins=64, max_value=32), exp_resolved=SimpleNamespace(weight=1.0, n_bins=2, max_value=1),
                        rank_loss=SimpleNamespace(use_listnet_loss=False, weight=0.0), log_statistics=False)
    xg = xt.clone(); xg[~gm] = float("nan")
    # (its calc_lddt writes into a float32 buffer: the coordinates float32, as its training runs them - float's bar)
    xg = xg.float()
    torch.set_default_dtype(torch.float32)
    tot, parts = cl({}, {"X_pred_rollout_L": x[None].float(), "plddt": lpl[None].reshape(1, -1, 50), "pae": lpa[None], "pde": lpd[None],
                         "exp_resolved": lrs[None].reshape(1, -1, 2)},
                    {"X_gt_L": xg[None], "crd_mask_L": gm[None], "seq": seq, "is_real_atom": is_real, "atom_frames": torch.tensor(atom_frames).long(),
                     "frame_atom_idxs": frame_idx, "rep_atom_idxs": rep_idx})
    for name, mine, key in (("pLDDT", cv[0], "plddt_loss"), ("PDE", cv[1], "pde_loss"), ("resolved", cv[3], "exp_resolved_loss")):
        check(name, mine, float(parts[key]), 1e-6)
    pae32 = float(parts["pae_loss"])
    torch.set_default_dtype(torch.float64)
    tot.backward()
    # (the PAE is RF3's formula in double here: held to RF3's own run in float64; its float32 run - a frame's BLAS
    # products, on CPU here and otherwise on a GPU - moves an error across a bin edge now and then, reported beside it)
    lpa64 = torch.tensor(rd("lPae64").reshape(n, n, 64), requires_grad=True)
    xg64 = xt.clone(); xg64[~gm] = float("nan")
    li64 = {"seq": seq, "atom_frames": torch.tensor(atom_frames).long()}
    binned, lg64, valid = cl.calc_pae(li64, x[None], torch.nan_to_num(xg64)[None], gm[None], lpa64[None], frame_idx)
    pae64 = (cl.cce(lg64, binned) * valid).sum() / (valid.sum() + cl.eps)     # (its forward's two lines after calc_pae)
    pae64.backward()
    check("PAE", cv[2], float(pae64), 1e-9)
    print(f"  (PAE, RF3 in float32   C++ {cv[2]:.10f}  RF3 {pae32:.10f}  rel {abs(cv[2] - pae32) / abs(pae32):.2e} - its precision's floor)")
    def back(g, K):   # (its [I, NHEAVY, K] gradient onto our dense slots)
        out = np.zeros((A, K))
        for a_ in range(A): out[a_] = g[tok_of[a_], a_ - first[tok_of[a_]]].numpy()
        return out
    grad_check("d pLDDT / d logits", flat(rd("gPl50"), 50), back(lpl.grad, 50), 1e-6)
    grad_check("d resolved / d logits", flat(rd("gRs2"), 2), back(lrs.grad, 2), 1e-6)
    grad_check("d PDE / d logits", rd("gPde64").reshape(n, n, 64), lpd.grad.numpy(), 1e-6)
    grad_check("d PAE / d logits", rd("gPae64").reshape(n, n, 64), lpa64.grad.numpy(), 1e-9)

# ---- the symmetry resolution: RF3's own SubunitSymmetryResolution and ResidueSymmetryResolution on the same
# prediction (the heme's copies and some residues' symmetric atoms swapped) and the same automorphism groups
if os.path.exists(f"{D}/symX.bin"):
    from rf3.loss.af3_losses import ResidueSymmetryResolution, SubunitSymmetryResolution
    xs = T(flat(rd("symX"), 3))[None]
    entity = np.fromfile(f"{D}/entity.bin", dtype=np.float64).astype(int) if os.path.exists(f"{D}/entity.bin") else None
    mol_iid = torch.tensor(tok[:, 4].astype(int))[tok_of]
    first_ent = {}                                       # (a molecule's entity its first token's and its atom count, rf3sym.h's)
    for t in range(n): first_ent.setdefault(int(tok[t, 4]), int(entity[t]))
    size = np.bincount(tok[:, 4].astype(int)[tok_of.numpy()])
    key = {}
    for c in sorted(first_ent): key.setdefault((first_ent[c], int(size[c])), len(key))
    mol_ent = torch.tensor([key[(first_ent[int(tok[t, 4])], int(size[int(tok[t, 4])]))] for t in tok_of.numpy()])
    xg = xt.clone(); xg[~gm] = float("nan")
    sub = SubunitSymmetryResolution()
    x_al, m_al = sub._resolve_subunits(mol_ent, mol_iid, torch.arange(A), xg, gm, xs)
    mine = flat(rd("symSub"), 3); mine_m = flat(rd("symSubGm"), 1)[:, 0] > 0
    e1 = float(np.abs(np.nan_to_num(x_al[0].numpy()) - mine).max()); e1m = int((m_al[0].numpy() != mine_m).sum())
    worst = worst_of(worst, e1 / 1e-12 + e1m)
    print(f"  subunits               worst |difference| {e1:.1e}, masks differing {e1m}")
    gflat = rd("symGroups").astype(int); groups = []; at_ = 0
    while at_ < len(gflat):
        k_, len_ = gflat[at_], gflat[at_ + 1]; at_ += 2
        rows = gflat[at_:at_ + k_ * len_].reshape(k_, len_); at_ += k_ * len_
        groups.append(np.vectorize(slot_at.get)(rows))
    li = {"X_gt_L": x_al.clone(), "crd_mask_L": m_al.clone()}
    li = ResidueSymmetryResolution()({"X_L": xs}, li, groups)
    mine = flat(rd("symRes"), 3); mine_m = flat(rd("symResGm"), 1)[:, 0] > 0
    e2 = float(np.abs(np.nan_to_num(li["X_gt_L"][0].numpy()) - mine).max()); e2m = int((li["crd_mask_L"][0].numpy() != mine_m).sum())
    worst = worst_of(worst, e2 / 1e-12 + e2m)
    print(f"  residues               {len(groups)} groups, worst |difference| {e2:.1e}, masks differing {e2m}")

ok = worst < 1
print(f"worst {worst:.2e} of each bar  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
