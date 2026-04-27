import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

N_POS_QUBITS = 6
LATTICE_SIZE = 2 ** N_POS_QUBITS
START_POS = LATTICE_SIZE // 2


def _increment(qc, pos_qubits, ctrl_qubit):
    n = len(pos_qubits)
    for i in range(n - 1, 0, -1):
        controls = [ctrl_qubit] + list(pos_qubits[:i])
        qc.mcx(controls, pos_qubits[i])
    qc.cx(ctrl_qubit, pos_qubits[0])


def _decrement(qc, pos_qubits, ctrl_qubit):
    for q in pos_qubits:
        qc.x(q)
    _increment(qc, pos_qubits, ctrl_qubit)
    for q in pos_qubits:
        qc.x(q)


def _step(qc, coin_qubit, pos_qubits):
    qc.h(coin_qubit)
    qc.x(coin_qubit)
    _increment(qc, pos_qubits, coin_qubit)
    qc.x(coin_qubit)
    _decrement(qc, pos_qubits, coin_qubit)


def _prepare_initial(qc, coin_qubit, pos_qubits, coin_state, start_pos):
    bits = [(start_pos >> i) & 1 for i in range(len(pos_qubits))]
    for bit, q in zip(bits, pos_qubits):
        if bit:
            qc.x(q)
    if coin_state == "|0>":
        pass
    elif coin_state == "sym+i":
        qc.h(coin_qubit)
        qc.s(coin_qubit)
    else:
        raise ValueError(coin_state)


def build_big_walk(num_steps, coin_state="|0>"):
    coin = QuantumRegister(1, "coin")
    pos = QuantumRegister(N_POS_QUBITS, "pos")
    qc = QuantumCircuit(coin, pos)
    coin_q = coin[0]
    pos_qs = list(pos)
    _prepare_initial(qc, coin_q, pos_qs, coin_state, START_POS)
    for _ in range(num_steps):
        _step(qc, coin_q, pos_qs)
    return qc


def position_distribution_big(statevector):
    probs = np.abs(np.asarray(statevector)) ** 2
    pos_probs = np.zeros(LATTICE_SIZE)
    for idx, p in enumerate(probs):
        coin_bit = idx & 1
        pos_val = (idx >> 1) & (LATTICE_SIZE - 1)
        pos_probs[pos_val] += p
    return pos_probs


def run_walk(num_steps, coin_state="|0>"):
    qc = build_big_walk(num_steps, coin_state)
    qc.save_statevector()
    sim = AerSimulator(method="statevector")
    result = sim.run(qc).result()
    sv = np.asarray(result.get_statevector(qc))
    return position_distribution_big(sv)


def variance(probs):
    offsets = np.arange(LATTICE_SIZE) - START_POS
    mean = np.sum(offsets * probs)
    var = np.sum((offsets - mean) ** 2 * probs)
    return mean, var


def main():
    ts = [5, 10, 15, 20, 25, 30]
    print(f"{'t':>4} {'mean':>10} {'sigma':>10} {'sigma/t':>10}")
    print("-" * 40)
    for t in ts:
        probs = run_walk(t, coin_state="|0>")
        mean, var = variance(probs)
        sigma = np.sqrt(var)
        print(f"{t:>4d} {mean:>10.4f} {sigma:>10.4f} {sigma/t:>10.4f}")

    print()
    


    probs30 = run_walk(30, coin_state="|0>")
    probs30_sym = run_walk(30, coin_state="sym+i")
    np.savez("/home/asymptotic_data.npz",
             probs_asym=probs30, probs_sym=probs30_sym,
             lattice_size=LATTICE_SIZE, start=START_POS)
    print(f"\nSaved t=30 distributions to asymptotic_data.npz")
    print(f"  Asymmetric (|0>): max prob = {probs30.max():.4f} at "
          f"offset {np.argmax(probs30) - START_POS:+d}")
    print(f"  Symmetric:        max prob = {probs30_sym.max():.4f} at "
          f"offset {np.argmax(probs30_sym) - START_POS:+d}")


if __name__ == "__main__":
    main()
