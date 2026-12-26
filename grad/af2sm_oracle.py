"""The oracle for grad/af2sm.cuh as AlphaFold 2 trains it: DeepMind's own structure module (alphafold/model/folding.py,
generate_affines: the eight FoldIterations, the side chain on each, the rotation's gradient stopped between them), in
float64 on a checkpoint's own weights (params_model_*.npz), under jax.vjp with the cotangents grad/test-af2sm --dump
drew - held against the native module's outputs and its gradients into the single, the pair and every parameter.

    PYTHONPATH=<an alphafold checkout> ~/.venv-lfjax/bin/python grad/af2sm_oracle.py <dump dir> <params_model_1_ptm.npz>

Read here into the native layout: the trajectory's quaternions as rotation matrices and its translations in angstroms
(StructureModule's position_scale), the last iteration's group frames flat, its atoms masked to the residue's atom14
(the native module zeroes an absent atom; frames_and_literature_positions_to_atom14_pos leaves it on its group's
origin). The monomer checkpoint fuses k and v (kv_scalar, kv_point_local) and lays a point projection out x | y | z
across the heads, where the native module splits them (cpp/featurise/af2_weights.h's views): its gradients are cut
the same way.
"""
import sys

from _nan_guard import nan_first_key

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
import haiku as hk  # noqa: E402
from alphafold.model import config as af_config, folding, prng, quat_affine, r3  # noqa: E402
from alphafold.common import residue_constants as rc  # noqa: E402

D = sys.argv[1] + "/"
rd = lambda n: np.fromfile(D + n + ".bin", dtype=np.float64)
L, N = (int(v) for v in rd("meta"))
aatype = rd("aatype").astype(np.int32)
single = jnp.asarray(rd("single").reshape(L, 384))
pair = jnp.asarray(rd("pair").reshape(L, L, 128))
npz = np.load(sys.argv[2])
PRE = "alphafold/alphafold_iteration/"
params = {}
for k in npz.files:
    if k.startswith(PRE + "structure_module"):
        mod, name = k[len(PRE):].split("//")
        params.setdefault(mod, {})[name] = jnp.asarray(npz[k], jnp.float64)

cfg = af_config.model_config("model_1_ptm")
sm_cfg = cfg.model.heads.structure_module
gcfg = cfg.model.global_config
gcfg.deterministic = True


class SM(hk.Module):
    def __init__(self):
        super().__init__(name="structure_module")

    def __call__(self, s, z):
        batch = {"seq_mask": jnp.ones(L), "aatype": jnp.asarray(aatype)}
        return folding.generate_affines({"single": s, "pair": z}, batch, sm_cfg, gcfg, is_training=False,
                                        safe_key=prng.SafeKey(jax.random.PRNGKey(0)))


fwd = hk.transform(lambda s, z: SM()(s, z))
mask14 = jnp.asarray(np.array([[1.0 if n else 0.0 for n in rc.restype_name_to_atom14_names[
    ([rc.restype_1to3[r] for r in rc.restypes] + ["UNK"])[a]]] for a in aatype]))


def native(p, s, z):
    out = fwd.apply(p, None, s, z)
    aff = quat_affine.QuatAffine.from_tensor(out["affine"])
    rot = jnp.stack([jnp.stack(row, -1) for row in aff.rotation], -2).reshape(N, L, 9)
    traj = jnp.concatenate([rot, jnp.stack(aff.translation, -1) * sm_cfg.position_scale], -1)
    sc = out["sc"]
    frames = r3.rigids_to_tensor_flat12(jax.tree_util.tree_map(lambda x: x[-1], sc["frames"]))
    pos = r3.vecs_to_tensor(jax.tree_util.tree_map(lambda x: x[-1], sc["atom_pos"])) * mask14[..., None]
    return (traj, out["act"], sc["unnormalized_angles_sin_cos"].reshape(N, L, 14), sc["angles_sin_cos"].reshape(N, L, 14),
            pos, frames)


outs, vjp = jax.vjp(native, params, single, pair)
cts = (rd("c_traj").reshape(N, L, 12), rd("c_act").reshape(L, 384), rd("c_un").reshape(N, L, 14),
       rd("c_angles").reshape(N, L, 14), rd("c_pos14").reshape(L, 14, 3), rd("c_frames").reshape(L, 8, 12))
gp, gs, gz = vjp(tuple(jnp.asarray(c) for c in cts))

worst = []
def held(name, ours, ref, tol):
    ours, ref = np.asarray(ours, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1)
    e = np.sqrt(np.mean((ours - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-30)
    worst.append((e, name))
    print(f"  {name:72s} {'ok ' if e <= tol else 'BAD'} relRMS {e:.2e}")
    return e <= tol


ok = True
print("outputs (native float32 against DeepMind's in float64)")
for n, o in zip(["traj", "act", "un", "angles", "pos14", "frames"], outs):
    ok &= held(n, rd(n), o, 1e-5)
print("gradients")
ok &= held("d single", rd("g_single"), gs, 1e-4)
ok &= held("d pair", rd("g_pair"), gz, 1e-4)
S, H, Pq, Pv = sm_cfg.num_scalar_qk, sm_cfg.num_head, sm_cfg.num_point_qk, sm_cfg.num_point_v
IPA = "structure_module/fold_iteration/invariant_point_attention"


def dm_grad(name):
    """the native parameter's gradient, cut from DeepMind's"""
    mod, leaf = name.rsplit("/", 1)
    g = lambda m, l: np.asarray(gp[m][l])
    if mod == IPA:
        return g(IPA, leaf)
    if mod.startswith(IPA + "/"):
        sub = mod[len(IPA) + 1:]
        lead = (384,) if leaf == "weights" else ()
        if sub == "q_scalar_projection":
            return g(IPA + "/q_scalar", leaf)
        if sub in ("k_scalar_projection", "v_scalar_projection"):
            kv = g(IPA + "/kv_scalar", leaf).reshape(lead + (H, 2 * S))
            return kv[..., :S] if sub[0] == "k" else kv[..., S:]
        if sub == "q_point_projection/point_projection":
            q = g(IPA + "/q_point_local", leaf).reshape(lead + (3, H, Pq))
            return np.moveaxis(q, -3, -2)
        if sub in ("k_point_projection/point_projection", "v_point_projection/point_projection"):
            kv = np.moveaxis(g(IPA + "/kv_point_local", leaf).reshape(lead + (3, H, Pq + Pv)), -3, -2)
            return kv[..., :Pq] if sub[0] == "k" else kv[..., Pq:]
        return g(mod, leaf)
    if mod.endswith("fold_iteration/quat_rigid/rigid"):
        return g(mod.replace("quat_rigid/rigid", "affine_update"), leaf)
    return g(mod, leaf)


# two gradients are zero in exact arithmetic - the key's bias and the pair bias's (each adds one constant to every
# logit of a query's softmax over the keys) - so each is held absolutely, to its own weights' gradient's scale
ZERO = {IPA + "/k_scalar_projection/bias": IPA + "/k_scalar_projection/weights",
        IPA + "/attention_2d/bias": IPA + "/attention_2d/weights"}
names = [line.split()[0] for line in open(D + "params.txt")]
for k, name in enumerate(names):
    if name in ZERO:
        ref = np.sqrt(np.mean(np.asarray(dm_grad(ZERO[name])) ** 2))
        e = np.sqrt(np.mean(rd(f"p{k}") ** 2)) / ref
        worst.append((e, name))
        print(f"  {'d ' + name + ' (zero)':72s} {'ok ' if e <= 1e-5 else 'BAD'} |ours| / |d weights| {e:.2e}")
        ok &= e <= 1e-5
        continue
    ok &= held("d " + name, rd(f"p{k}"), dm_grad(name), 1e-4)
worst.sort(key=nan_first_key, reverse=True)
print(f"worst: {worst[0][0]:.2e} ({worst[0][1]})")
print("ALL HELD" if ok else "SOME DIFFER")
sys.exit(0 if ok else 1)
