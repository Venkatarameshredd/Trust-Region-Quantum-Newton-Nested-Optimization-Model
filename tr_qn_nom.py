# ==============================================================================
# TR-QN-NOM: Trust-Region Quantum-Newton Nested Optimization Model
# Complete Single-Cell Google Colab Implementation
# ==============================================================================

import time
import random
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ==============================================================================
# 1. EXACT STATEVECTOR SIMULATOR & QUANTUM GATES
# ==============================================================================
I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)

def rx_mat(theta):
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)

def ry_mat(theta):
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)

def rz_mat(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=np.complex128)

def kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out

def pauli_string_matrix(pauli_dict, n_qubits):
    pmap = {'I': I2, 'X': X2, 'Y': Y2, 'Z': Z2}
    return kron_all([pmap[pauli_dict.get(q, 'I')] for q in range(n_qubits)])

def apply_1q(psi, gate, target, n_qubits):
    psi_t = psi.reshape([2] * n_qubits)
    psi_t = np.tensordot(gate, psi_t, axes=([1], [target]))
    psi_t = np.moveaxis(psi_t, 0, target)
    return psi_t.reshape(-1)

def apply_cnot(psi, control, target, n_qubits):
    psi_t = psi.reshape([2] * n_qubits).copy()
    idx = [slice(None)] * n_qubits
    idx[control] = 1
    idx = tuple(idx)
    t_sub = target - 1 if control < target else target
    psi_t[idx] = np.flip(psi_t[idx], axis=t_sub)
    return psi_t.reshape(-1)

def apply_circuit(psi0, ops, params, n_qubits):
    psi = psi0.copy()
    p_idx = 0
    for op in ops:
        kind = op[0]
        if kind == 'RX':
            psi = apply_1q(psi, rx_mat(params[p_idx]), op[1], n_qubits); p_idx += 1
        elif kind == 'RY':
            psi = apply_1q(psi, ry_mat(params[p_idx]), op[1], n_qubits); p_idx += 1
        elif kind == 'RZ':
            psi = apply_1q(psi, rz_mat(params[p_idx]), op[1], n_qubits); p_idx += 1
        elif kind == 'CNOT':
            psi = apply_cnot(psi, op[1], op[2], n_qubits)
        elif kind == 'P2Q':
            th = params[p_idx]; p_idx += 1
            psi = np.cos(th / 2.0) * psi - 1j * np.sin(th / 2.0) * (op[3] @ psi)
    return psi

def count_params(ops):
    return sum(1 for op in ops if op[0] in ('RX', 'RY', 'RZ', 'P2Q'))

def circuit_depth(ops, n_qubits):
    layers = [0] * n_qubits
    for op in ops:
        if op[0] == 'CNOT':
            d = max(layers[op[1]], layers[op[2]]) + 1
            layers[op[1]] = d; layers[op[2]] = d
        elif op[0] == 'P2Q':
            d = max(layers[op[1]], layers[op[2]]) + 3
            layers[op[1]] = d; layers[op[2]] = d
        else:
            layers[op[1]] += 1
    return max(layers) if layers else 0

def state_fidelity(psi1, psi2):
    return float(np.abs(np.vdot(psi1, psi2)) ** 2)

def infidelity(psi1, psi2):
    return 1.0 - state_fidelity(psi1, psi2)

# ==============================================================================
# 2. QUANTUM SUBROUTINE Q: TRUST-REGION RIEMANNIAN QUANTUM NEWTON
# ==============================================================================
def cost_p1(psi, H):
    return float(np.real(np.vdot(psi, H @ psi)))

def tr_quantum_newton_p1(psi, H, maximize=False, mu=0.05, delta_tr=0.40):
    H_eff = -H if maximize else H
    E = float(np.real(np.vdot(psi, H_eff @ psi)))
    D = len(psi)
    I_D = np.eye(D, dtype=np.complex128)
    H_shift = H_eff - E * I_D
    P_perp = I_D - np.outer(psi, psi.conj())

    g_perp = P_perp @ (H_shift @ psi)
    if np.linalg.norm(g_perp) < 1e-11:
        return psi.copy()

    H_tan = P_perp @ H_shift @ P_perp
    H_tan = 0.5 * (H_tan + H_tan.conj().T)
    evals, evecs = np.linalg.eigh(H_tan)

    coeffs = evecs.conj().T @ g_perp
    delta = -(evecs @ (coeffs / np.maximum(np.abs(evals), mu)))
    delta = P_perp @ delta

    d_norm = np.linalg.norm(delta)
    if d_norm < 1e-12:
        return psi.copy()
    if d_norm > delta_tr:
        delta = delta * (delta_tr / d_norm)

    best_cand, best_val = psi.copy(), E
    for s in (1.0, 0.5, 0.25, 0.125):
        cand = psi + s * delta
        cand /= np.linalg.norm(cand)
        val = float(np.real(np.vdot(cand, H_eff @ cand)))
        if val < best_val:
            best_val, best_cand = val, cand
            break
    return best_cand

def build_M_D_p2(F, D):
    return F + F.reshape(D, D, D, D).transpose(1, 0, 3, 2).reshape(D * D, D * D)

def cost_p2(psi, F):
    z2 = np.kron(psi, psi)
    return float(np.real(np.vdot(z2, F @ z2)))

def tr_quantum_newton_p2(psi, F, M_D, mu=0.05, delta_tr=0.40):
    D = len(psi)
    M4 = M_D.reshape(D, D, D, D)
    dim2 = 2 * D
    x0 = np.concatenate([psi.real, psi.imag])

    def grad_real(v):
        u = v[:D] + 1j * v[D:]
        nrm = np.linalg.norm(u)
        u /= nrm
        Dz = np.einsum('abcd,b,c,d->a', M4, np.conj(u), u, u)
        g_c = (2.0 / nrm) * (Dz - np.vdot(u, Dz) * u)
        return np.concatenate([g_c.real, g_c.imag])

    g0 = grad_real(x0)
    if np.linalg.norm(g0) < 1e-10:
        return psi.copy()

    h = 1e-4
    Hess = np.zeros((dim2, dim2))
    for i in range(dim2):
        ei = np.zeros(dim2); ei[i] = h
        Hess[:, i] = (grad_real(x0 + ei) - grad_real(x0 - ei)) / (2.0 * h)
    Hess = 0.5 * (Hess + Hess.T)

    evals, evecs = np.linalg.eigh(Hess)
    dx = -(evecs @ ((evecs.T @ g0) / np.maximum(np.abs(evals), mu)))
    delta = dx[:D] + 1j * dx[D:]
    delta -= np.vdot(psi, delta) * psi

    d_norm = np.linalg.norm(delta)
    if d_norm < 1e-12:
        return psi.copy()
    if d_norm > delta_tr:
        delta = delta * (delta_tr / d_norm)

    f0 = cost_p2(psi, F)
    best_cand, best_val = psi.copy(), f0
    for s in (1.0, 0.5, 0.25, 0.125):
        cand = psi + s * delta
        cand /= np.linalg.norm(cand)
        val = cost_p2(cand, F)
        if val < best_val:
            best_val, best_cand = val, cand
            break
    return best_cand

# ==============================================================================
# 3. CLASSICAL SUBROUTINE C: HYBRID BFGS->QNG + ODD-Y COMMUTATOR SYNTHESIS
# ==============================================================================
def optimize_fixed_bfgs(psi0, ops, init_params, target_psi, n_qubits, maxiter=60):
    if len(init_params) == 0:
        return init_params, infidelity(target_psi, apply_circuit(psi0, ops, init_params, n_qubits))
    res = minimize(
        lambda p: infidelity(target_psi, apply_circuit(psi0, ops, p, n_qubits)),
        np.array(init_params, dtype=np.float64),
        method='BFGS', options={'maxiter': maxiter, 'gtol': 1e-7}
    )
    return res.x, float(res.fun)

def qng_optimize_pqc(psi0, ops, init_params, target_psi, n_qubits, n_steps=14, reg=1e-4):
    n_p = len(init_params)
    if n_p == 0:
        return init_params, infidelity(target_psi, apply_circuit(psi0, ops, init_params, n_qubits))
    params = np.array(init_params, dtype=np.float64)
    D, I_p = len(psi0), np.eye(n_p)

    for _ in range(n_steps):
        psi = apply_circuit(psi0, ops, params, n_qubits)
        c_curr = infidelity(target_psi, psi)
        if c_curr < 1e-8:
            break
        J = np.empty((D, n_p), dtype=np.complex128)
        for k in range(n_p):
            ps = params.copy(); ps[k] += np.pi
            J[:, k] = 0.5 * apply_circuit(psi0, ops, ps, n_qubits)
        grad = -2.0 * np.real(np.vdot(psi, target_psi) * (target_psi.conj() @ J))
        if np.linalg.norm(grad) < 1e-8:
            break
        psi_J = psi.conj() @ J
        G = np.real(J.conj().T @ J - np.outer(psi_J.conj(), psi_J))
        G = 0.5 * (G + G.T)
        delta = np.linalg.solve(G + reg * I_p, -grad)
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            cand = params + alpha * delta
            if infidelity(target_psi, apply_circuit(psi0, ops, cand, n_qubits)) < c_curr:
                params = cand; accepted = True; break
        if not accepted:
            break
    return params, infidelity(target_psi, apply_circuit(psi0, ops, params, n_qubits))

def hybrid_optimize_pqc(psi0, ops, init_params, target_psi, n_qubits, eps0=0.002):
    params, c1 = optimize_fixed_bfgs(psi0, ops, init_params, target_psi, n_qubits, maxiter=35)
    if c1 > eps0 and len(params) > 0:
        params, c1 = qng_optimize_pqc(psi0, ops, params, target_psi, n_qubits, n_steps=12)
    return params, c1

def build_commutator_pool(n_qubits):
    pool = []
    for q in range(n_qubits):
        for g_name, p_sym in (('RX', 'X'), ('RY', 'Y'), ('RZ', 'Z')):
            pool.append(((g_name, q), pauli_string_matrix({q: p_sym}, n_qubits)))
    if n_qubits >= 2:
        pairs = [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)] if n_qubits <= 4 \
                else [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
        for (i, j) in pairs:
            for p1 in ('X', 'Y', 'Z'):
                for p2 in ('X', 'Y', 'Z'):
                    G = pauli_string_matrix({i: p1, j: p2}, n_qubits)
                    pool.append((('P2Q', i, j, G), G))
    return pool

def commutator_expand(psi_base, target_psi, ops_existing, n_qubits, pool, eps0=0.002, max_gates=6, max_depth=None):
    T_ops = []
    T_params = np.array([], dtype=np.float64)
    psi_curr = psi_base.copy()
    best_c2 = infidelity(target_psi, psi_curr)

    for _ in range(max_gates):
        if best_c2 <= eps0:
            break
        ov = np.vdot(psi_curr, target_psi)
        curr_d = circuit_depth(ops_existing + T_ops, n_qubits)
        best_op, best_grad, best_score = None, 0.0, -1.0

        for op_tuple, G_mat in pool:
            cand_d = circuit_depth(ops_existing + T_ops + [op_tuple], n_qubits)
            if max_depth is not None and cand_d > max_depth:
                continue
            delta_d = max(0, cand_d - curr_d)
            grad0 = -float(np.imag(ov * np.vdot(target_psi, G_mat @ psi_curr)))
            score = abs(grad0) / (1.0 + 1.5 * delta_d)
            if score > best_score and abs(grad0) > 1e-10:
                best_score = score
                best_grad = grad0
                best_op = op_tuple

        if best_op is None:
            break

        T_ops.append(best_op)
        T_params = np.append(T_params, -0.15 * np.sign(best_grad))
        T_params, best_c2 = optimize_fixed_bfgs(psi_base, T_ops, T_params, target_psi, n_qubits, maxiter=25)
        psi_curr = apply_circuit(psi_base, T_ops, T_params, n_qubits)

    return T_ops, T_params, best_c2

# ==============================================================================
# 4. TR-QN-NOM CORE SOLVER
# ==============================================================================
def run_tr_qn_nom(
    n_qubits, init_ops, init_params, cost_fn, target_fn,
    n_iters=25, eps0=0.002, max_depth=None, obj_fn=None, pool=None
):
    t0 = time.time()
    psi0 = np.zeros(2 ** n_qubits, dtype=np.complex128); psi0[0] = 1.0
    ops = list(init_ops)
    params = np.array(init_params, dtype=np.float64)
    psi_curr = apply_circuit(psi0, ops, params, n_qubits)

    if pool is None:
        pool = build_commutator_pool(n_qubits)

    costs = [cost_fn(psi_curr)]
    c1_hist = []
    depths = [circuit_depth(ops, n_qubits)]
    consec_ok = 0
    last_probed_obj = None

    for it in range(n_iters):
        z_prime = target_fn(psi_curr)
        c1_init = infidelity(z_prime, psi_curr)
        c1_hist.append(c1_init)

        new_params, c1_opt = hybrid_optimize_pqc(psi0, ops, params, z_prime, n_qubits, eps0=eps0)

        if c1_opt <= eps0:
            params = new_params
            consec_ok += 1
        else:
            consec_ok = 0
            if (max_depth is None) or (circuit_depth(ops, n_qubits) < max_depth):
                psi_step1 = apply_circuit(psi0, ops, new_params, n_qubits)
                T_ops, T_params, _ = commutator_expand(
                    psi_step1, z_prime, ops, n_qubits, pool, eps0=eps0, max_gates=6, max_depth=max_depth
                )
                ops = ops + T_ops
                params = np.concatenate([new_params, T_params])
            else:
                params = new_params

        # Basin Hand-Off
        if obj_fn is not None and consec_ok >= 2 and it >= 3 and len(params) > 0:
            res = minimize(
                lambda p: obj_fn(apply_circuit(psi0, ops, p, n_qubits)),
                params, method='BFGS', options={'maxiter': 15}
            )
            cand_psi = apply_circuit(psi0, ops, res.x, n_qubits)
            if obj_fn(cand_psi) < obj_fn(apply_circuit(psi0, ops, params, n_qubits)):
                params = res.x

        # Cached Symmetry / Saddle-Escape Probe + Zero-Depth Parameter Kick
        if obj_fn is not None and it >= 2:
            psi_now = apply_circuit(psi0, ops, params, n_qubits)
            curr_obj = obj_fn(psi_now)
            need_probe = (last_probed_obj is None) or (abs(curr_obj - last_probed_obj) > 1e-3)
            if need_probe and abs(cost_fn(psi_now) - costs[-1]) < 1e-4:
                last_probed_obj = curr_obj
                best_esc = (curr_obj, ops, params)

                for q in range(n_qubits):
                    p_ops = ops + [('RY', q)]
                    if max_depth is not None and circuit_depth(p_ops, n_qubits) > max_depth:
                        continue
                    p_p = np.append(params, 0.8)
                    res_p = minimize(lambda p: obj_fn(apply_circuit(psi0, p_ops, p, n_qubits)),
                                     p_p, method='BFGS', options={'maxiter': 20})
                    if res_p.fun < best_esc[0] - 1e-3:
                        best_esc = (res_p.fun, p_ops, res_p.x)

                if best_esc[0] >= curr_obj - 1e-3 and len(params) > 0:
                    for k in range(len(params)):
                        p_k = params.copy(); p_k[k] += 1.0
                        res_k = minimize(lambda p: obj_fn(apply_circuit(psi0, ops, p, n_qubits)),
                                         p_k, method='BFGS', options={'maxiter': 20})
                        if res_k.fun < best_esc[0] - 1e-3:
                            best_esc = (res_k.fun, ops, res_k.x)
                            break

                if best_esc[0] < curr_obj - 1e-3:
                    ops, params = best_esc[1], best_esc[2]
                    consec_ok = 0

        psi_curr = apply_circuit(psi0, ops, params, n_qubits)
        costs.append(cost_fn(psi_curr))
        depths.append(circuit_depth(ops, n_qubits))

    return {
        "costs": np.array(costs),
        "c1": np.array(c1_hist),
        "depths": np.array(depths),
        "n_gates": len(ops),
        "time": time.time() - t0,
        "psi": psi_curr
    }

# ==============================================================================
# 5. RUN TR-QN-NOM ON ALL FIVE BENCHMARK TASKS
# ==============================================================================
print("=" * 78)
print("TR-QN-NOM: TRUST-REGION QUANTUM-NEWTON NESTED OPTIMIZATION RESULTS")
print("=" * 78)

# --- TASK 1: Max-Cut (4 qubits) ---
n_mc = 4
I16 = np.eye(16, dtype=np.complex128)
H_mc = sum(0.5 * (I16 - pauli_string_matrix({u: 'Z', v: 'Z'}, n_mc)) for u, v in [(0,1),(1,2),(2,3),(3,0)]) * 0.5
mc_init_ops = [('RY', q) for q in range(n_mc)] + [('CNOT', q, (q + 1) % n_mc) for q in range(n_mc)] + [('RZ', q) for q in range(n_mc)]
pool_4q = build_commutator_pool(n_mc)

mc_tr_pqc = []
for s in range(4):
    np.random.seed(100 + s)
    p0 = np.random.uniform(-0.8, 0.8, size=count_params(mc_init_ops))
    mc_tr_pqc.append(run_tr_qn_nom(
        n_mc, mc_init_ops, p0,
        lambda z: cost_p1(z, H_mc),
        lambda z: tr_quantum_newton_p1(z, H_mc, maximize=True),
        n_iters=25, obj_fn=lambda z: -cost_p1(z, H_mc), pool=pool_4q
    ))

# --- TASK 2: Higher-Order Polynomial Optimization p=2 (2 qubits) ---
n_poly = 2
A_poly = kron_all([X2, X2, X2, X2]) + kron_all([Y2, Y2, Y2, Y2]) + kron_all([Z2, Z2, Z2, Z2])
M_D_poly = build_M_D_p2(A_poly, 4)
poly_init_ops = [('RY', 0), ('RZ', 0), ('RY', 1), ('RZ', 1), ('CNOT', 0, 1), ('RY', 0), ('RY', 1)]
pool_2q = build_commutator_pool(n_poly)

poly_tr_pqc = []
np.random.seed(200)
for ang in np.linspace(0, 2 * np.pi, 5, endpoint=False) + 0.25:
    z_vec = np.array([1.0, 1.3 * np.cos(ang), 1.3 * np.sin(ang), 0.0], dtype=np.complex128)
    z_vec /= np.linalg.norm(z_vec)
    p0, _ = optimize_fixed_bfgs(np.array([1, 0, 0, 0], dtype=np.complex128), poly_init_ops,
                                np.random.uniform(-1, 1, count_params(poly_init_ops)), z_vec, n_poly)
    poly_tr_pqc.append(run_tr_qn_nom(
        n_poly, poly_init_ops, p0,
        lambda z: cost_p2(z, A_poly),
        lambda z: tr_quantum_newton_p2(z, A_poly, M_D_poly),
        n_iters=20, obj_fn=lambda z: cost_p2(z, A_poly), pool=pool_2q
    ))

# --- TASK 3: 4-Qubit Spin Hamiltonian Ground State (Hartree-Fock init) ---
n_ham = 4
H_ham = (
    -1.0 * pauli_string_matrix({0: 'Z'}, n_ham) - 1.0 * pauli_string_matrix({1: 'Z'}, n_ham)
    + 0.5 * pauli_string_matrix({0: 'X', 1: 'X'}, n_ham) + 0.5 * pauli_string_matrix({1: 'Y', 2: 'Y'}, n_ham)
    + 0.5 * pauli_string_matrix({2: 'Z', 3: 'Z'}, n_ham) + 0.3 * pauli_string_matrix({0: 'X', 2: 'X'}, n_ham)
)
hf_ops = [('RX', 0), ('RX', 1)]
hf_params = np.array([np.pi, np.pi])
exact_e0 = float(np.min(np.linalg.eigvalsh(H_ham)))

ham_tr_pqc = run_tr_qn_nom(
    n_ham, hf_ops, hf_params,
    lambda z: cost_p1(z, H_ham),
    lambda z: tr_quantum_newton_p1(z, H_ham),
    n_iters=25, obj_fn=lambda z: cost_p1(z, H_ham), pool=pool_4q
)

# --- TASK 4 & 5: Global Observable Optimization under Depth Cap (n=4, 6; Dmax=5) ---
bp_tr_data = {}
D_max_bp = 5
for n_q in (4, 6):
    I_n = np.eye(2 ** n_q, dtype=np.complex128)
    obs_glob = 0.5 * (I_n + pauli_string_matrix({q: 'Z' for q in range(n_q)}, n_q))
    ref_ops = [('RY', q) for q in range(n_q)]
    ref_p = np.full(n_q, np.pi / 4.0)
    pool_q = build_commutator_pool(n_q)
    tr_r = []
    for _ in range(3):
        tr_r.append(run_tr_qn_nom(
            n_q, ref_ops, ref_p,
            lambda z, M=obs_glob: cost_p1(z, M),
            lambda z, M=obs_glob: tr_quantum_newton_p1(z, M),
            n_iters=15, max_depth=D_max_bp,
            obj_fn=lambda z, M=obs_glob: cost_p1(z, M), pool=pool_q
        ))
    bp_tr_data[n_q] = tr_r

# ==============================================================================
# 6. RESULTS SUMMARY TABLE
# ==============================================================================
def iters_to_target(arr, target, tol=1e-3):
    hits = np.where(np.abs(arr - target) <= tol)[0]
    return int(hits[0]) if len(hits) > 0 else ">max"

print(f"\n{'Task':<26} | {'Final Cost/E':<12} | {'Iters (<=1e-3)':<14} | {'Depth':<6} | {'Time(s)':<7}")
print("-" * 76)

for name, r_list, tgt in [
    ("Max-Cut (mean, opt=2.0)", mc_tr_pqc, 2.0),
    ("Poly p=2 (mean, opt=0.0)", poly_tr_pqc, 0.0),
]:
    f_val = np.mean([r["costs"][-1] for r in r_list])
    its = [iters_to_target(r["costs"], tgt) for r in r_list]
    it_val = np.mean([x if isinstance(x, int) else len(r_list[0]["costs"]) - 1 for x in its])
    d_val = np.mean([r["depths"][-1] for r in r_list])
    t_val = np.mean([r["time"] for r in r_list])
    print(f"{name:<26} | {f_val:<12.5f} | {it_val:<14.1f} | {d_val:<6.1f} | {t_val:<7.2f}")

print(f"{'4Q Ham (E0=' + f'{exact_e0:.3f})':<26} | {ham_tr_pqc['costs'][-1]:<12.5f} | {str(iters_to_target(ham_tr_pqc['costs'], exact_e0)):<14} | {ham_tr_pqc['depths'][-1]:<6d} | {ham_tr_pqc['time']:<7.2f}")

for n_q in (4, 6):
    r_list = bp_tr_data[n_q]
    f_val = np.mean([r["costs"][-1] for r in r_list])
    d_val = np.mean([r["depths"][-1] for r in r_list])
    t_val = np.mean([r["time"] for r in r_list])
    print(f"{f'Global Z^{n_q} (opt=0.0)':<26} | {f_val:<12.5f} | {'--':<14} | {d_val:<6.1f} | {t_val:<7.2f}")

# ==============================================================================
# 7. TR-QN-NOM CONVERGENCE PLOTS
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
ax.axhline(2.0, color='k', linestyle=':', label='Exact Optimum (2.0)')
ax.plot(np.mean([r["costs"] for r in mc_tr_pqc], axis=0), 'r-s', markersize=4, linewidth=2, label='TR-QN-NOM')
ax.set_title("1. 4-Qubit Max-Cut Convergence")
ax.set_xlabel("Iteration"); ax.set_ylabel("Scaled Cost $H_c/2$"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
poly_mean = np.mean([r["costs"] for r in poly_tr_pqc], axis=0)
ax.plot(np.maximum(poly_mean, 1e-12), 'r-s', markersize=4, linewidth=2, label='TR-QN-NOM')
ax.set_yscale('log')
ax.set_title("2. Higher-Order Polynomial ($p=2$) [Log Cost]")
ax.set_xlabel("Iteration"); ax.set_ylabel("Cost $f(Z)$ (log scale)"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.axhline(exact_e0, color='k', linestyle=':', label=f'Exact $E_0$ ({exact_e0:.5f})')
ax.plot(ham_tr_pqc["costs"], 'r-s', markersize=4, linewidth=2, label='TR-QN-NOM')
ax.set_title("3. 4-Qubit Spin Hamiltonian Ground-State Energy")
ax.set_xlabel("Iteration"); ax.set_ylabel("Energy"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 1]
for n_q, ls in [(4, '-'), (6, '--')]:
    tr_a = np.array([r["costs"] for r in bp_tr_data[n_q]])
    ax.plot(np.arange(tr_a.shape[1]), tr_a.mean(axis=0), color='tab:red', linestyle=ls, linewidth=2.2, label=f'TR-QN-NOM $n={n_q}$')
ax.set_title(f"4. Global Observable $Z^{{\\otimes n}}$ ($D_{{max}}={D_max_bp}$)")
ax.set_xlabel("Iteration"); ax.set_ylabel("Normalized Cost"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()
