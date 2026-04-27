import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from quantum_walk import build_walk_circuit, position_distribution
from qiskit_aer import AerSimulator
from asymptotic_walk import run_walk as run_big_walk, variance as variance_big, START_POS, LATTICE_SIZE

mpl.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def get_dist_8(num_steps, coin_state):
    qc = build_walk_circuit(num_steps=num_steps, coin_state=coin_state, start_pos=4)
    qc.save_statevector()
    sim = AerSimulator(method="statevector")
    result = sim.run(qc).result()
    sv = np.asarray(result.get_statevector(qc))
    return position_distribution(sv)


def fig_t3_comparison(savepath):
    p_asym = get_dist_8(3, "|0>")
    p_sym = get_dist_8(3, "sym+i")

    rel = np.array([(k - 4) if (k - 4) >= -4 else (k - 4 + 8) for k in range(8)])
    offsets = np.array([k - 4 for k in range(8)])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    width = 0.7

    axes[0].bar(offsets, p_asym, width=width, color="#c1442e", edgecolor="black", linewidth=0.5)
    axes[0].set_title(r"Initial coin: $|0\rangle$  (asymmetric)")
    axes[0].set_xlabel("Position relative to start")
    axes[0].set_ylabel("Probability")
    axes[0].set_xticks(offsets)
    axes[0].set_ylim(0, 0.7)
    axes[0].axvline(0, color="gray", linewidth=0.5, linestyle="--")
    peak_idx = np.argmax(p_asym)
    axes[0].annotate(f"P = {p_asym[peak_idx]:.3f}",
                     xy=(offsets[peak_idx], p_asym[peak_idx]),
                     xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=9)

    axes[1].bar(offsets, p_sym, width=width, color="#2e6fc1", edgecolor="black", linewidth=0.5)
    axes[1].set_title(r"Initial coin: $\frac{1}{\sqrt{2}}(|0\rangle + i|1\rangle)$  (symmetric)")
    axes[1].set_xlabel("Position relative to start")
    axes[1].set_xticks(offsets)
    axes[1].axvline(0, color="gray", linewidth=0.5, linestyle="--")

    fig.suptitle("Hadamard quantum walk on 8-cycle, $t = 3$ steps", y=1.02)
    fig.tight_layout()
    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved {savepath}")
    return p_asym, p_sym


def fig_asymptotic(savepath):
    p_asym = run_big_walk(30, "|0>")
    p_sym = run_big_walk(30, "sym+i")
    offsets = np.arange(LATTICE_SIZE) - START_POS

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    xmin, xmax = -32, 32
    mask = (offsets >= xmin) & (offsets <= xmax)

    axes[0].bar(offsets[mask], p_asym[mask], width=0.95, color="#c1442e",
                edgecolor="none")
    axes[0].set_title(r"Initial coin: $|0\rangle$")
    axes[0].set_xlabel("Position relative to start")
    axes[0].set_ylabel("Probability")
    axes[0].set_xlim(xmin, xmax)

    axes[1].bar(offsets[mask], p_sym[mask], width=0.95, color="#2e6fc1",
                edgecolor="none")
    axes[1].set_title(r"Initial coin: $\frac{1}{\sqrt{2}}(|0\rangle + i|1\rangle)$")
    axes[1].set_xlabel("Position relative to start")
    axes[1].set_xlim(xmin, xmax)

    fig.suptitle(r"Hadamard quantum walk, $t = 30$ steps (statevector simulation)", y=1.02)
    fig.tight_layout()
    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved {savepath}")


def classical_walk_distribution(t):
    from math import comb
    positions = np.arange(-t, t + 1)
    probs = np.zeros_like(positions, dtype=float)
    for k in range(t + 1):
        pos = 2 * k - t
        probs[pos + t] = comb(t, k) / (2 ** t)
    return positions, probs


def fig_classical_vs_quantum(savepath, t=30):
    pos_c, p_c = classical_walk_distribution(t)
    p_q = run_big_walk(t, "|0>")
    offsets_q = np.arange(LATTICE_SIZE) - START_POS

    fig, ax = plt.subplots(figsize=(8, 4))
    xmin, xmax = -32, 32
    mask = (offsets_q >= xmin) & (offsets_q <= xmax)

    ax.bar(offsets_q[mask], p_q[mask], width=0.9, color="#c1442e",
           alpha=0.85, label="Quantum (Hadamard, $|0\\rangle$ initial)", edgecolor="none")
    ax.bar(pos_c, p_c, width=0.9, color="#444", alpha=0.6,
           label="Classical (symmetric)", edgecolor="none")
    ax.set_xlabel("Position relative to start")
    ax.set_ylabel("Probability")
    ax.set_xlim(xmin, xmax)
    ax.set_title(f"Quantum vs classical random walk, $t = {t}$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved {savepath}")


def fig_scaling(savepath):
    ts = np.array([2, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30])
    sigma_q_asym = []
    sigma_q_sym = []
    for t in ts:
        p_a = run_big_walk(int(t), "|0>")
        p_s = run_big_walk(int(t), "sym+i")
        _, va = variance_big(p_a)
        _, vs = variance_big(p_s)
        sigma_q_asym.append(np.sqrt(va))
        sigma_q_sym.append(np.sqrt(vs))
    sigma_q_asym = np.array(sigma_q_asym)
    sigma_q_sym = np.array(sigma_q_sym)
    sigma_classical = np.sqrt(ts)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(ts, sigma_q_asym, "o-", color="#c1442e", label=r"Quantum ($|0\rangle$ initial)", markersize=6)
    ax.loglog(ts, sigma_q_sym, "s-", color="#2e6fc1", label=r"Quantum (symmetric initial)", markersize=6)
    ax.loglog(ts, sigma_classical, "^-", color="#444", label=r"Classical: $\sigma = \sqrt{t}$", markersize=6)

    ax.loglog(ts, 0.5412 * ts, ":", color="#2e6fc1", alpha=0.5,
              label=r"Konno limit: $\sigma = \sqrt{1-1/\sqrt{2}}\, t$")

    ax.set_xlabel(r"Number of steps $t$")
    ax.set_ylabel(r"Standard deviation $\sigma$")
    ax.set_title("Spreading scaling: quantum (ballistic) vs classical (diffusive)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved {savepath}")


if __name__ == "__main__":
    p_asym, p_sym = fig_t3_comparison("/home/fig_A_t3.png")
    fig_asymptotic("/home/fig_B_t30.png")
    fig_classical_vs_quantum("/home/fig_C_classical_vs_quantum.png", t=30)
    fig_scaling("/home/fig_D_scaling.png")
    print("\nAll figures saved.")
