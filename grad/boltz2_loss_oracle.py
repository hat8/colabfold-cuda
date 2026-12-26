"""The oracle for grad/boltz2loss.h: Boltz-2's OWN training losses (boltz 2.2.1, pip install boltz), imported and called -
AtomDiffusion.compute_loss (modules/diffusionv2.py), distogram_loss (loss/distogramv2.py), confidence_loss
(loss/confidencev2.py, token level, alpha_pae 1), bfactor_loss_fn (loss/bfactor.py) - on the case test-boltz2loss
writes, their gradients by autograd, against the C++ side's values and gradients.

    ~/venv_boltz/bin/python grad/boltz2_loss_oracle.py <case dir>

The feature dict is built here as boltz's featuriser builds it, from the case's slots and names and by Boltz-2's own
tables: token_to_rep_atom from const.res_to_disto_atom, the R set from const.res_to_center_atom (a modified residue's
first atom for both, data/parse/mmcif.py's atom_center = atom_disto = 0), frames_idx and frame_resolved_mask as
featurizerv2.process_token_features finds them - the ligand frames through its own compute_frames_nonpolymer - and
the distogram target as it bins it. The atoms are the case's existing slots in token order, as boltz lays them out.
"""
import sys

from _nan_guard import worst_of

import numpy as np
import torch

from boltz.data import const
from boltz.data.feature.featurizerv2 import compute_frames_nonpolymer
from boltz.model.loss.bfactor import bfactor_loss_fn
from boltz.model.loss.confidencev2 import confidence_loss
from boltz.model.loss.distogramv2 import distogram_loss
from boltz.model.modules.diffusionv2 import AtomDiffusion

torch.set_default_dtype(torch.float64)
D = sys.argv[1]
rd = lambda name: np.fromfile(f"{D}/{name}.bin", dtype=np.float64)
vals = rd("values")
n, dense = int(vals[10]), int(vals[11])
sigma = vals[9]
exists = rd("exists").astype(bool)
live = np.nonzero(exists)[0]
A = len(live)
xs = lambda v: v.reshape(-1, 3)[live]
x0, xgt = xs(rd("x")), xs(rd("xt"))
gm = rd("gm")[live]
bf = rd("bf")[live]
tok = rd("tok").reshape(n, 6)
is_dna, is_rna, is_lig, is_mod = (tok[:, k] > 0 for k in range(4))
asym = tok[:, 4].astype(int)
aatype = tok[:, 5].astype(int)
names_raw = rd("names").reshape(-1, 4).astype(int)
name = ["".join(chr(c + 32) for c in names_raw[i] if c > 0) for i in live]
token_of = live // dense
start = np.searchsorted(token_of, np.arange(n))

AF3 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
       "THR", "TRP", "TYR", "VAL", "UNK", "-", "A", "G", "C", "U", "DA", "DG", "DC", "DT", "N"]
mol_type = np.where(is_lig, const.chain_type_ids["NONPOLYMER"], np.where(is_dna, const.chain_type_ids["DNA"],
                    np.where(is_rna, const.chain_type_ids["RNA"], const.chain_type_ids["PROTEIN"])))


def res_name(t):
    r = AF3[aatype[t]]
    if r == "N" and is_dna[t]:
        return "DN"
    return r


def atom(t, nm):
    for a in range(start[t], start[t + 1] if t + 1 < n else A):
        if name[a] == nm:
            return a
    raise KeyError((t, nm))


rep, center = np.zeros(n, int), np.zeros(n, int)
for t in range(n):
    if is_lig[t] or is_mod[t]:
        rep[t] = center[t] = start[t]
    else:
        rep[t] = atom(t, const.res_to_disto_atom[res_name(t)])
        center[t] = atom(t, const.res_to_center_atom[res_name(t)])

# frames (featurizerv2.process_token_features): standard protein N CA C, a nucleotide C1' C3' C4', otherwise none
frame_data, frame_mask = [], []
for t in range(n):
    rn = res_name(t)
    ntok = (start[t + 1] if t + 1 < n else A) - start[t]
    rtype = "UNK" if (is_mod[t] and not (is_dna[t] or is_rna[t])) else rn
    f, ok = [start[t]] * 3, False
    if ntok < 3 or rtype in ["PAD", "UNK", "-"] or is_lig[t]:
        pass
    elif mol_type[t] == const.chain_type_ids["PROTEIN"]:
        f = [atom(t, "N"), atom(t, "CA"), atom(t, "C")]
        ok = bool(gm[f[0]] and gm[f[1]] and gm[f[2]])
    else:
        f = [atom(t, "C1'"), atom(t, "C3'"), atom(t, "C4'")]
        ok = bool(gm[f[0]] and gm[f[1]] and gm[f[2]])
    frame_data.append(f); frame_mask.append(ok)


class Tokenized:   # the fields compute_frames_nonpolymer reads
    pass


data = Tokenized()
data.tokens = np.zeros(n, dtype=[("asym_id", int), ("mol_type", int)])
data.tokens["asym_id"], data.tokens["mol_type"] = asym, mol_type
frame_data, frame_mask = compute_frames_nonpolymer(data, xgt, gm.astype(bool), token_of, frame_data, frame_mask)

# our selections against these: slots -> this flat atom order
slot_to_atom = -np.ones(n * dense, int); slot_to_atom[live] = np.arange(A)
sel = rd("sel").reshape(n, 6).astype(int)
mapped = lambda v: np.where(v >= 0, slot_to_atom[np.maximum(v, 0)], -1)
bad = [(t, k) for t in range(n) for k, (mine, theirs) in enumerate([(mapped(sel[t, 0]), rep[t]), (mapped(sel[t, 1]), center[t])]) if mine != theirs]
polymer_frames = [t for t in range(n) if not is_lig[t]]
bad += [(t, "frame") for t in polymer_frames if list(mapped(sel[t, 2:5])) != list(frame_data[t])]
print(f"selections: distogram atom, centre atom, polymer frames - {len(bad)} tokens differ" + (f": {bad[:6]}" if bad else ""))
if bad:
    sys.exit(1)

one = lambda idx, k: torch.nn.functional.one_hot(torch.tensor(idx), k).double()
rset = [center[t] for t in range(n) if mol_type[t] != const.chain_type_ids["NONPOLYMER"] and gm[center[t]]]
T = lambda a: torch.tensor(np.asarray(a))[None]
feats = {
    "atom_to_token": one(token_of, n)[None],
    "token_to_rep_atom": one(rep, A)[None],
    "r_set_to_rep_atom": one(rset, A)[None],
    "mol_type": T(mol_type).long(),
    "asym_id": T(asym).long(),
    "token_pad_mask": torch.ones(1, n),
    "atom_pad_mask": torch.ones(1, A),
    "atom_resolved_mask": T(gm),
    "coords": T(xgt),
    "frames_idx": T(frame_data).long(),
    "frame_resolved_mask": T(frame_mask).bool(),
    "token_disto_mask": T(gm[rep]),
    "bfactor": T(bf),
}
td = torch.cdist(T(xgt)[0][rep], T(xgt)[0][rep])
feats["disto_target"] = torch.nn.functional.one_hot((td.unsqueeze(-1) > torch.linspace(2, 22, 63)).sum(-1), 64).double()[None, :, :, None]

ours = {k: rd(k) for k in ["dx", "gDg", "gPl", "gPde", "gPae", "gRs", "gBf"]}
worst = [0.0]


def report(label, a, b):
    a, b = float(a), float(b)
    e = abs(a - b) / max(abs(b), 1e-30)
    worst[0] = worst_of(worst[0], e)
    print(f"  {label:24s} ours {a: .10f}  boltz {b: .10f}  {e:.1e}")


def grad_report(label, mine, ref):
    mine, ref = np.asarray(mine).ravel(), np.asarray(ref).ravel()
    e = np.linalg.norm(mine - ref) / max(np.linalg.norm(ref), 1e-30)
    worst[0] = worst_of(worst[0], e)
    print(f"  {label:24s} gradient relative {e:.1e}")


# ---- diffusion: compute_loss on a bare AtomDiffusion (it reads self.loss_weight, sigma_data and zero)
diff = object.__new__(AtomDiffusion)
torch.nn.Module.__init__(diff)
diff.sigma_data = 16.0
diff.register_buffer("zero", torch.tensor(0.0), persistent=False)
xp = T(x0).clone().requires_grad_(True)
out = AtomDiffusion.compute_loss(diff, feats, {"denoised_atom_coords": xp, "sigmas": torch.tensor([sigma]),
                                               "aligned_true_atom_coords": T(xgt)}, nucleotide_loss_weight=5.0,
                                 ligand_loss_weight=10.0, add_smooth_lddt_loss=True)
out["loss"].backward()
report("mse", vals[0], out["loss_breakdown"]["mse_loss"] / diff.loss_weight(torch.tensor(sigma)))
report("smooth_lddt", vals[1], out["loss_breakdown"]["smooth_lddt_loss"])
report("diffusion total", vals[2], out["loss"])
grad_report("diffusion d/dx", ours["dx"].reshape(-1, 3)[live], xp.grad[0])

# ---- distogram
lg = torch.tensor(rd("lDg").reshape(n, n, 64))[None, :, :, None].requires_grad_(True)
dl, _ = distogram_loss({"pdistogram": lg}, feats)
dl.backward()
report("distogram", vals[3], dl)
grad_report("distogram d/dlogits", ours["gDg"], lg.grad)

# ---- confidence (each term alone, so each gradient is its own); the per-token heads at slot 0
slot0 = lambda v, k: v.reshape(n, dense, k)[:, 0, :]
heads = {
    "plddt_logits": torch.tensor(slot0(rd("lPl"), 50))[None].requires_grad_(True),
    "pde_logits": torch.tensor(rd("lPde").reshape(n, n, 64))[None].requires_grad_(True),
    "pae_logits": torch.tensor(rd("lPae").reshape(n, n, 64))[None].requires_grad_(True),
    "resolved_logits": torch.tensor(slot0(rd("lRs"), 2))[None].requires_grad_(True),
    "sample_atom_coords": T(x0).float(),
}
# (its features and targets in float32, as in training: get_target_lddt casts its selections with .float(); the
# logits stay float64, so the gradients are compared at float64)
f32 = {k: v.float() if v.is_floating_point() else v for k, v in feats.items()}
torch.set_default_dtype(torch.float32)     # (its torch.eye masks take the default)
cl = confidence_loss(heads, f32, T(xgt).float(), T(gm).float(), token_level_confidence=True, alpha_pae=1.0)
torch.set_default_dtype(torch.float64)
for key, label, idx, g, k in [("plddt_loss", "plddt", 4, "gPl", 50), ("pde_loss", "pde", 5, "gPde", 0),
                              ("pae_loss", "pae", 6, "gPae", 0), ("resolved_loss", "resolved", 7, "gRs", 2)]:
    term = cl["loss_breakdown"][key]
    head = {"plddt": "plddt_logits", "pde": "pde_logits", "pae": "pae_logits", "resolved": "resolved_logits"}[label]
    gr, = torch.autograd.grad(term, heads[head], retain_graph=True)
    report(label, vals[idx], term)
    mine = slot0(ours[g], k) if k else ours[g]
    grad_report(f"{label} d/dlogits", mine, gr)
    if k:   # (every other slot untouched)
        rest = ours[g].reshape(n, dense, k)[:, 1:, :]
        assert not rest.any(), f"{label}: a gradient off slot 0"
report("confidence (summed)", vals[4] + vals[5] + vals[6] + vals[7], cl["loss"])

# ---- B-factor
lb = torch.tensor(rd("lBf").reshape(n, 64))[None].requires_grad_(True)
bl = bfactor_loss_fn({"pbfactor": lb}, f32)
bl.backward()
report("bfactor", vals[8], bl)
grad_report("bfactor d/dlogits", ours["gBf"], lb.grad)

# (weighted_rigid_align takes its SVD in float32, so the mse and its gradient carry float32's rotation; everything
# else is float64 end to end)
bar = 1e-5
print(f"worst {worst[0]:.1e}  {'PASS' if worst[0] < bar else 'FAIL'} (bar {bar:.0e}: the alignment's float32 SVD)")
sys.exit(0 if worst[0] < bar else 1)
