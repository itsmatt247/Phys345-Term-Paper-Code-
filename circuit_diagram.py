import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.visualization import circuit_drawer


def build_one_step_circuit_labeled():
    coin = QuantumRegister(1, "coin")
    pos  = QuantumRegister(3, "pos")
    qc   = QuantumCircuit(coin, pos)

    qc.x(pos[2])
    qc.barrier(label="init")

    qc.h(coin[0])
    qc.barrier(label="coin")

    qc.x(coin[0])
    qc.mcx([coin[0], pos[0], pos[1]], pos[2])
    qc.ccx(coin[0], pos[0], pos[1])
    qc.cx(coin[0], pos[0])
    qc.x(coin[0])
    qc.barrier(label="shift +1")

    for q in [pos[0], pos[1], pos[2]]:
        qc.x(q)
    qc.mcx([coin[0], pos[0], pos[1]], pos[2])
    qc.ccx(coin[0], pos[0], pos[1])
    qc.cx(coin[0], pos[0])
    for q in [pos[0], pos[1], pos[2]]:
        qc.x(q)
    qc.barrier(label="shift -1")

    return qc


def build_symmetric_prep():
    coin = QuantumRegister(1, "coin")
    qc   = QuantumCircuit(coin)
    qc.h(coin[0])
    qc.s(coin[0])
    return qc


if __name__ == "__main__":
    qc = build_one_step_circuit_labeled()
    fig_circ = qc.draw(output="mpl",
                       style={"backgroundcolor": "#FFFFFF",
                              "linecolor": "#222222",
                              "textcolor": "#111111",
                              "gatefacecolor": "#e8f0fe",
                              "barrierfacecolor": "#ddd"},
                       fold=60,
                       plot_barriers=True,
                       initial_state=False)
    fig_circ.suptitle("One step of the Hadamard quantum walk: $U = S(H \\otimes I)$",
                      fontsize=11, y=1.01)
    fig_circ.savefig("/home/claude/fig_E_circuit.png", dpi=180, bbox_inches="tight")
    plt.close(fig_circ)
    print("Saved fig_E_circuit.png")

    qc2 = build_symmetric_prep()
    fig2 = qc2.draw(output="mpl",
                    style={"backgroundcolor": "#FFFFFF",
                           "textcolor": "#111111",
                           "gatefacecolor": "#e8f0fe"},
                    initial_state=True)
    fig2.suptitle(r"Symmetric coin preparation: $|0\rangle \to \frac{1}{\sqrt{2}}(|0\rangle + i|1\rangle)$",
                  fontsize=11, y=1.05)
    fig2.savefig("/home/fig_E2_sym_prep.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print("Saved fig_E2_sym_prep.png")
