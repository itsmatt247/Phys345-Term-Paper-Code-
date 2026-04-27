import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister


def _increment_mod8(qc: QuantumCircuit, pos_qubits, ctrl_qubit):
    q0, q1, q2 = pos_qubits
    qc.mcx([ctrl_qubit, q0, q1], q2)
    qc.ccx(ctrl_qubit, q0, q1)
    qc.cx(ctrl_qubit, q0)


def _decrement_mod8(qc: QuantumCircuit, pos_qubits, ctrl_qubit):
    q0, q1, q2 = pos_qubits
    qc.x(q0); qc.x(q1); qc.x(q2)
    _increment_mod8(qc, pos_qubits, ctrl_qubit)
    qc.x(q0); qc.x(q1); qc.x(q2)


def quantum_walk_step(qc: QuantumCircuit, coin_qubit, pos_qubits):
    qc.h(coin_qubit)

    qc.x(coin_qubit)
    _increment_mod8(qc, pos_qubits, coin_qubit)
    qc.x(coin_qubit)

    _decrement_mod8(qc, pos_qubits, coin_qubit)


def prepare_initial_state(qc: QuantumCircuit, coin_qubit, pos_qubits,
                          coin_state="|0>", start_pos=4):
    if not (0 <= start_pos < 8):
        raise ValueError("start_pos must be in 0..7")
    bits = [(start_pos >> i) & 1 for i in range(3)]
    for bit, q in zip(bits, pos_qubits):
        if bit == 1:
            qc.x(q)

    if coin_state == "|0>":
        pass
    elif coin_state == "|1>":
        qc.x(coin_qubit)
    elif coin_state == "sym+i":
        qc.h(coin_qubit)
        qc.s(coin_qubit)
    elif coin_state == "sym-i":
        qc.h(coin_qubit)
        qc.sdg(coin_qubit)
    else:
        raise ValueError(f"Unknown coin_state: {coin_state}")


def build_walk_circuit(num_steps: int, coin_state: str = "|0>",
                       start_pos: int = 4, measure: bool = False):
    coin = QuantumRegister(1, "coin")
    pos = QuantumRegister(3, "pos")
    if measure:
        creg = ClassicalRegister(3, "c")
        qc = QuantumCircuit(coin, pos, creg)
    else:
        qc = QuantumCircuit(coin, pos)

    coin_q = coin[0]
    pos_qs = [pos[0], pos[1], pos[2]]

    prepare_initial_state(qc, coin_q, pos_qs, coin_state=coin_state,
                          start_pos=start_pos)

    for _ in range(num_steps):
        quantum_walk_step(qc, coin_q, pos_qs)

    if measure:
        for i, q in enumerate(pos_qs):
            qc.measure(q, creg[i])

    return qc


def position_distribution(statevector: np.ndarray):
    probs = np.abs(statevector) ** 2
    pos_probs = np.zeros(8)
    for idx, p in enumerate(probs):
        coin_bit = idx & 1
        pos_val = (idx >> 1) & 7
        pos_probs[pos_val] += p
    return pos_probs


def relative_positions(start_pos: int = 4):
    return np.array([(k - start_pos) if (k - start_pos) <= 3
                     else (k - start_pos - 8) for k in range(8)])


if __name__ == "__main__":
    qc = build_walk_circuit(num_steps=3, coin_state="|0>", start_pos=4)
    print(qc.draw(fold=120))
    print(f"\nNum qubits: {qc.num_qubits}")
    print(f"Depth: {qc.depth()}")
    print(f"Gate counts: {dict(qc.count_ops())}")
