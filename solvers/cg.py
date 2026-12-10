"""Conjugate gradient and preconditioned conjugate gradient (Section 1.5, algorithms as in the lecture notes)."""

import numpy as np

from tools.plotting import plot_iterations_and_time, plot_two_convergence_histories
from tools.timing import timed

from .discretization import discretization_function
from .ssor import GaussSeidelSplitting_function, SSOR_preconditioner


def PCG_function(Ah, fh, u0, tol, maxit, M_inv):
    """Run PCG with preconditioner r -> M_inv(r); return u, k and the relative residual history.

    The stopping test and the history use the residual r^k = fh - Ah u^k (assignment eq. (3)),
    not the preconditioned residual; r^k is updated recursively as in the lecture notes.
    """

    # initialization
    u = u0.copy()
    r = fh - Ah @ u
    norm_fh = np.linalg.norm(fh)
    res_vec = [np.linalg.norm(r) / norm_fh]

    # p^0 = 0 makes the first search direction p^1 = z^0
    p = np.zeros_like(r)
    rTz_old = 1.0
    k = 0

    while res_vec[-1] > tol and k < maxit:

        # iteration counter
        k += 1

        # preconditioning z^(k-1) = M^{-1} r^(k-1)
        z = M_inv(r)
        rTz_new = r @ z

        # search direction p^k = z^(k-1) + beta_k p^(k-1)
        beta = rTz_new / rTz_old
        p = z + beta * p
        rTz_old = rTz_new

        # step length alpha_k and updates of the iterate and the residual
        Ap = Ah @ p
        alpha = rTz_old / (p @ Ap)
        u += alpha * p
        r -= alpha * Ap

        res_vec.append(np.linalg.norm(r) / norm_fh)

    return u, k, np.array(res_vec)


def CG_function(Ah, fh, u0, tol, maxit):
    """Run CG without preconditioning: PCG with M^{-1} = I reduces to plain CG."""
    return PCG_function(Ah, fh, u0, tol, maxit, lambda r: r)


def run(N_scenarios, omega, tol, maxit, Nruns_CPUtimes, figures_dir):
    """Section 2.6: convergence history and computational cost of CG and SSOR-PCG.

    Returns {'CG': {...}, 'SSOR-PCG': {...}} with 'K', 'time' and 'setup' per N, for the time scaling figure.
    """
    print("\n3. CG AND SSOR-PCG")

    n_scenarios = (N_scenarios+1)**2

    # preprocessing
    relres_CG_hist, relres_PCG_hist = [], []
    CPUtimes_CG, CPUtimes_PCG = np.zeros(len(N_scenarios)), np.zeros(len(N_scenarios))
    setup_times_PCG = np.zeros(len(N_scenarios))
    NumberIterations_CG, NumberIterations_PCG = np.zeros(len(N_scenarios), dtype=int), np.zeros(len(N_scenarios), dtype=int)

    def setup_SSOR(Ah, n):
        D, _, _, M1, M2, _, _ = GaussSeidelSplitting_function(Ah, n, omega)
        return SSOR_preconditioner(D, M1, M2, omega)

    # loop over scenarios
    for nl, N in enumerate(N_scenarios):
        h, n, u_ref, fh, Ah, u0 = discretization_function(N)

        # CG
        (u_CG, k_CG, res_vec_CG), CPUtimes_CG[nl] = timed(lambda: CG_function(Ah, fh, u0, tol, maxit), Nruns_CPUtimes)
        NumberIterations_CG[nl] = k_CG
        relres_CG_hist.append(res_vec_CG)

        # SSOR-PCG (preconditioner setup timed separately, excluded from the iteration time as the assignment requires)
        M_SSOR_inv, setup_times_PCG[nl] = timed(lambda: setup_SSOR(Ah, n), Nruns_CPUtimes)
        (u_PCG, k_PCG, res_vec_PCG), CPUtimes_PCG[nl] = timed(
            lambda: PCG_function(Ah, fh, u0, tol, maxit, M_SSOR_inv), Nruns_CPUtimes)
        NumberIterations_PCG[nl] = k_PCG
        relres_PCG_hist.append(res_vec_PCG)

    # output
    print("\nNumberIterations_CG:")
    print(NumberIterations_CG)
    print("\nCPUtimes_CG:")
    print(CPUtimes_CG)
    print("\nNumberIterations_PCG:")
    print(NumberIterations_PCG)
    print("\nCPUtimes_PCG:")
    print(CPUtimes_PCG)

    # figures: K = O(n^{1/2} log n) and CPU time = O(n^{3/2} log n), Section 1.5
    xdat1 = np.sqrt(n_scenarios) * np.log(n_scenarios)
    xdat2 = n_scenarios**(3/2) * np.log(n_scenarios)

    # CG and SSOR-PCG convergence histories side by side in one figure (Figure 4 of the report)
    plot_two_convergence_histories(relres_CG_hist, relres_PCG_hist, n_scenarios, tol, 'CG', 'SSOR-PCG',
                                   figures_dir, 'cg_pcg_convergence')
    plot_iterations_and_time(xdat1, NumberIterations_CG, r'$n^{1/2} \log n$',
                             xdat2, CPUtimes_CG, r'$n^{3/2} \log n$',
                             'CG', figures_dir, 'cg_cost')
    plot_iterations_and_time(xdat1, NumberIterations_PCG, r'$n^{1/2} \log n$',
                             xdat2, CPUtimes_PCG, r'$n^{3/2} \log n$',
                             'SSOR-PCG', figures_dir, 'ssor_pcg_cost')

    return {'CG': {'K': NumberIterations_CG, 'time': CPUtimes_CG, 'setup': np.zeros(len(N_scenarios))},
            'SSOR-PCG': {'K': NumberIterations_PCG, 'time': CPUtimes_PCG, 'setup': setup_times_PCG}}


if __name__ == "__main__":
    run(N_scenarios=np.array([40, 80, 120, 160, 200]), omega=1.5, tol=1e-10, maxit=20000, Nruns_CPUtimes=1,
        figures_dir="figures")
