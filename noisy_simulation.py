import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, depolarizing_error,
                               ReadoutError, thermal_relaxation_error)
from qiskit_aer.noise.errors import kraus_error
from quantum_walk import build_walk_circuit, position_distribution

mpl.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

P1Q  = 3e-4
P2Q  = 7e-3
PREAD = 0.02
N_SHOTS = 8192

N_QUBITS = 4


def build_noise_model():
    noise_model = NoiseModel()

    sq_error = depolarizing_error(P1Q, 1)
    for gate in ["h", "x", "s", "sdg"]:
        noise_model.add_all_qubit_quantum_error(sq_error, gate)

    tq_error = depolarizing_error(P2Q, 2)
    noise_model.add_all_qubit_quantum_error(tq_error, ["cx"])

    ccx_error = depolarizing_error(min(3 * P2Q, 0.99), 3)
    noise_model.add_all_qubit_quantum_error(ccx_error, ["ccx"])

    read_error = ReadoutError([[1 - PREAD, PREAD],
                               [PREAD,     1 - PREAD]])
    for q in range(N_QUBITS):
        noise_model.add_readout_error(read_error, [q])

    return noise_model


def run_noisy(circuit, noise_model, shots=N_SHOTS):
    sim = AerSimulator(noise_model=noise_model)
    tc = transpile(circuit, sim, basis_gates=noise_model.basis_gates,
                   optimization_level=0)
    result = sim.run(tc, shots=shots).result()
    counts = result.get_counts(tc)

    pos_probs = np.zeros(8)
    total = sum(counts.values())
    for bitstr, count in counts.items():
        bitstr = bitstr.replace(" ", "")
        pos_val = int(bitstr, 2)
        pos_probs[pos_val] += count / total
    return pos_probs


def run_ideal(num_steps, coin_state):
    qc = build_walk_circuit(num_steps=num_steps, coin_state=coin_state,
                            start_pos=4, measure=False)
    qc.save_statevector()
    sim = AerSimulator(method="statevector")
    result = sim.run(qc).result()
    sv = np.asarray(result.get_statevector(qc))
    return position_distribution(sv)


def main():
    noise_model = build_noise_model()
    print(f"Noise model basis gates: {noise_model.basis_gates}")
    print(f"Noise model: {noise_model}")
    print()

    offsets = np.array([k - 4 for k in range(8)])
    width = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=False)

    configs = [
        ("|0>",    r"Initial coin: $|0\rangle$ (asymmetric)",    "#c1442e"),
        ("sym+i",  r"Initial coin: $\frac{1}{\sqrt{2}}(|0\rangle+i|1\rangle)$ (symmetric)", "#2e6fc1"),
    ]

    for col, (coin_state, title, color) in enumerate(configs):
        p_ideal = run_ideal(3, coin_state)

        qc_noisy = build_walk_circuit(num_steps=3, coin_state=coin_state,
                                      start_pos=4, measure=True)
        p_noisy = run_noisy(qc_noisy, noise_model, shots=N_SHOTS)

        se_noisy = np.sqrt(p_noisy * (1 - p_noisy) / N_SHOTS)

        ax = axes[0, col]
        x = offsets.astype(float)
        ax.bar(x - width/2, p_ideal, width=width, color=color, alpha=0.9,
               label="Ideal (statevector)", edgecolor="black", linewidth=0.4)
        ax.bar(x + width/2, p_noisy, width=width, color=color, alpha=0.45,
               label=f"Noisy sim ({N_SHOTS} shots)", edgecolor="black", linewidth=0.4,
               yerr=se_noisy, capsize=3, error_kw={"linewidth": 0.8})
        ax.set_title(title)
        ax.set_xlabel("Position relative to start")
        ax.set_ylabel("Probability")
        ax.set_xticks(offsets)
        ax.legend(fontsize=9)
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")

        ax2 = axes[1, col]
        diff = np.abs(p_noisy - p_ideal)
        ax2.bar(offsets, diff, width=0.7, color="#888", edgecolor="black", linewidth=0.4)
        ax2.set_title(f"$|P_{{\\rm noisy}} - P_{{\\rm ideal}}|$")
        ax2.set_xlabel("Position relative to start")
        ax2.set_ylabel("Absolute error")
        ax2.set_xticks(offsets)
        ax2.axhline(PREAD, color="orange", linewidth=1, linestyle="--",
                    label=f"Readout error rate ({PREAD:.2f})")
        ax2.legend(fontsize=9)

        tvd = 0.5 * np.sum(diff)
        print(f"{coin_state}: Total variation distance (ideal vs noisy) = {tvd:.4f}")

    fig.suptitle(
        f"Hadamard quantum walk, $t=3$: ideal vs noisy simulation\n"
        f"(Depolarizing noise model: $p_{{1Q}}={P1Q}$, $p_{{2Q}}={P2Q}$, "
        f"readout error$={PREAD}$)",
        y=1.01
    )
    fig.tight_layout()
    fig.savefig("/home/fig_F_noisy.png")
    plt.close(fig)
    print("\nSaved fig_F_noisy.png")


if __name__ == "__main__":
    main()
