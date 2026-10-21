#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
Uslovni QCMRF za Loto 7/39 — deterministicka simulacija.

Izvor osnovne konstrukcije:
https://arxiv.org/abs/2405.14072

Moja adaptacija:
  1. QCMRF sa jedno- i dvokubitnim Z interakcijama na lancu.
  2. Uglovi kapija zavise od prethodna tri kola.
  3. Zajednicka Bornova raspodela uslovljena je tacno 7 jedinica.
  4. Tacna kontrakcija matrica, bez uzorkovanja.
  5. Hronoloski trening/validacija/test.
  6. Zavrsno ucenje na svim raspolozivim prelazima.
  7. Globalna pretraga NEXT sa granicama izvedenim iz mase podstabla.

Kvantno: parametrizovano kolo i njegova amplitudna raspodela.
Klasicno: simulacija, izvodi, Adam, normalizacija i pretraga maksimuma.
Nema izvrsavanja na stvarnom kvantnom procesoru.
Nema QDD, klasicnog ML regresora, slucajnih inicijalizacija ili uzorkovanja.

Numericke provere su deo programa; nisu dokaz prediktivnog kvaliteta.
"""


import csv
import hashlib
import math
import re
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import torch
    from numba import njit
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
except ImportError as exc:
    raise SystemExit(
        "Nedostaje zavisnost: "
        f"{exc}\nPotrebni paketi: numpy torch numba qiskit qiskit-aer.\n"
        "Program nista ne instalira."
    )

FILES = (
    "/Users/4c/Desktop/GHQ/data/loto7_4706_k84.csv",
    "/Users/4c/Desktop/GHQ/data/loto7_4706_k84_loto_2975.csv",
    "/Users/4c/Desktop/GHQ/data/loto7_4706_k84_loto_plus_1731.csv",
)

N_NUMBERS = 39
DRAW_SIZE = 7
WINDOW = 3

# Kandidati se biraju samo na validaciji.
REGULARIZATIONS = (0.001, 0.01)
MAX_EPOCHS = 80
VALIDATE_EVERY = 10
LEARNING_RATE = 0.02

# Delovi pune sume gradijenata radi ogranicenja memorije.
# Adam pravi SAMO JEDAN korak posle obrade cele istorije treninga.
CHUNK_SIZE = 128

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

REAL = torch.float64
COMPLEX = torch.complex128


def say(message):
    print(message, flush=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_draws(filename):
    path = Path(filename)
    rows = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=",", skipinitialspace=True)

        for line_no, fields in enumerate(reader, 1):
            fields = [item.strip() for item in fields]

            if len(fields) != DRAW_SIZE:
                raise ValueError(
                    f"{path.name}, red {line_no}: "
                    f"ocekivano 7 kolona, dobijeno {len(fields)}."
                )

            if any(re.fullmatch(r"[0-9]+", item) is None for item in fields):
                raise ValueError(
                    f"{path.name}, red {line_no}: nisu svi podaci celi brojevi."
                )

            values = [int(item) for item in fields]

            if any(v < 1 or v > N_NUMBERS for v in values):
                raise ValueError(
                    f"{path.name}, red {line_no}: broj izvan 1–39."
                )

            if len(set(values)) != DRAW_SIZE:
                raise ValueError(
                    f"{path.name}, red {line_no}: duplikat unutar kombinacije."
                )

            # Sortiranje unutar jednog kola ne menja hronologiju kola.
            rows.append(sorted(values))

    require(len(rows) >= 100, f"{path.name}: premalo redova za ovu podelu.")

    draws = np.asarray(rows, dtype=np.int64)
    binary = np.zeros((len(draws), N_NUMBERS), dtype=np.float64)
    binary[np.arange(len(draws))[:, None], draws - 1] = 1.0

    digest = hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()
    return draws, binary, digest


def make_samples(binary):
    """
    Za cilj t koriste se samo t-1, t-2, t-3.
    Nema skaliranja naucenog na buducim podacima.
    Kodiranje prisustva: 0 -> -1, 1 -> +1.
    """
    count = len(binary)
    x = np.stack(
        [binary[WINDOW - lag:count - lag]
         for lag in range(1, WINDOW + 1)],
        axis=-1,
    )
    x = 2.0 * x - 1.0
    y = binary[WINDOW:].astype(np.int64)

    next_x = np.stack(
        [binary[-lag] for lag in range(1, WINDOW + 1)],
        axis=-1,
    )
    next_x = 2.0 * next_x - 1.0

    require(len(x) == count - WINDOW, "Pogresan broj istorijskih prelaza.")
    return (
        torch.tensor(x, dtype=REAL),
        torch.tensor(y, dtype=torch.long),
        torch.tensor(next_x[None, ...], dtype=REAL),
    )


class QuantumModel:
    """
    Nema klasicnih skrivenih slojeva.

    Parametri neposredno odredjuju uglove RZ, RZZ, RX i RY kapija.
    Tensor theta: [vrsta ugla, kubit, bias + istorijski ulazi].
    Tensor edge: [veza, bias + kontekst veze].
    """

    def __init__(self, n=N_NUMBERS, window=WINDOW):
        self.n = n
        self.window = window

        theta = torch.zeros((3, n, window + 1), dtype=REAL)
        theta[0, :, 0] = 0.23
        theta[1, :, 0] = 0.41
        theta[2, :, 0] = -0.63

        # Fiksna, neslucajna inicijalizacija parametara kapija.
        # Ovo nije dodavanje suma podacima.
        for lag in range(window):
            theta[0, :, lag + 1] = 0.12 / (lag + 1)
            theta[1, :, lag + 1] = -0.08 / (lag + 1)
            theta[2, :, lag + 1] = 0.10 / (lag + 1)

        edge = torch.zeros((n - 1, 2), dtype=REAL)
        edge[:, 0] = 0.17
        edge[:, 1] = 0.07

        self.theta = torch.nn.Parameter(theta)
        self.edge = torch.nn.Parameter(edge)

    def parameters(self):
        return [self.theta, self.edge]

    def angles(self, x):
        values = (
            self.theta[:, :, 0].unsqueeze(0)
            + torch.einsum("bnw,cnw->bcn", x, self.theta[:, :, 1:])
        )

        # Interakcija poslednjeg poznatog prisustva susednih kubita.
        edge_context = x[:, :-1, 0] * x[:, 1:, 0]
        coupling = (
            self.edge[:, 0].unsqueeze(0)
            + self.edge[:, 1].unsqueeze(0) * edge_context
        )

        return values[:, 0], values[:, 1], values[:, 2], coupling

    def matrices(self, x):
        """
        Tacna amplitudna kontrakcija QCMRF kola:

            |+>^n -> exp(-i sum a_i Z_i - i sum b_i Z_i Z_{i+1})
                   -> lokalne RX pa RY kapije.

        Za izlazni bitstring y:
            amplitude(y) = [1,1] A_0[y0] ... A_{n-1}[yn-1] [1,1]^T

        Skriveni indeks ima dimenziju 2.
        Ne vrsi se skracivanje niti aproksimacija bond dimenzije.
        """
        a, rx, ry, coupling = self.angles(x)
        batch = x.shape[0]

        cx, sx = torch.cos(rx / 2), torch.sin(rx / 2)
        cy, sy = torch.cos(ry / 2), torch.sin(ry / 2)

        # U = RY @ RX
        u00 = cy * cx + 1j * sy * sx
        u01 = -sy * cx - 1j * cy * sx
        u10 = sy * cx - 1j * cy * sx
        u11 = cy * cx - 1j * sy * sx

        u = torch.stack(
            (
                torch.stack((u00, u01), dim=-1),
                torch.stack((u10, u11), dim=-1),
            ),
            dim=-2,
        )

        z = torch.tensor([1.0, -1.0], dtype=REAL)
        phase = torch.exp(-1j * a.unsqueeze(-1) * z)
        d = u * phase.unsqueeze(-2) / math.sqrt(2.0)

        zz = z[:, None] * z[None, :]
        e = torch.exp(
            -1j * coupling[:, :, None, None] * zz[None, None, :, :]
        )
        last = torch.eye(2, dtype=COMPLEX)[None, None].expand(
            batch, 1, 2, 2
        )
        e = torch.cat((e, last), dim=1)

        # [batch, kubit, izlazni bit, levi indeks, desni indeks]
        return d.unsqueeze(-1) * e.unsqueeze(2)


def quantum_statistics(model, x, y, k=DRAW_SIZE):
    """
    Vraca sirovu Bornovu masu stvarnog ishoda i masu svih ishoda
    sa tacno k jedinica. Njihov odnos je normalizovana raspodela
    nad legalnim kombinacijama.

    Ne dodaje se uniformna mesavina, pseudobrojanje ili dopuna.
    """
    a = model.matrices(x)
    batch, n = x.shape[:2]

    vector = torch.ones((batch, 2), dtype=COMPLEX)
    rho = torch.cat(
        (
            torch.ones((batch, 1, 4), dtype=COMPLEX),
            torch.zeros((batch, k, 4), dtype=COMPLEX),
        ),
        dim=1,
    )
    row_index = torch.arange(batch)

    for i in range(n):
        m0, m1 = a[:, i, 0], a[:, i, 1]

        t0 = torch.einsum(
            "bij,bkl->bikjl", m0, m0.conj()
        ).reshape(batch, 4, 4)
        t1 = torch.einsum(
            "bij,bkl->bikjl", m1, m1.conj()
        ).reshape(batch, 4, 4)

        stay = torch.bmm(rho, t0)
        take = torch.bmm(rho, t1)
        shifted = torch.cat(
            (torch.zeros_like(take[:, :1]), take[:, :-1]),
            dim=1,
        )
        rho = stay + shifted

        chosen = a[:, i][row_index, y[:, i]]
        vector = torch.bmm(vector[:, None, :], chosen).squeeze(1)

    amplitude = vector.sum(dim=-1)
    probability = amplitude.abs().square()
    partition = rho[:, k].sum(dim=-1)

    require(
        bool(torch.isfinite(probability).all().item()),
        "Nekonacna Bornova masa.",
    )
    require(
        bool(torch.isfinite(partition).all().item()),
        "Nekonacna normalizacija.",
    )
    require(
        float(partition.imag.abs().max().detach()) < 1e-8,
        "Normalizacija ima preveliki imaginarni ostatak.",
    )

    partition = partition.real

    require(
        bool((partition > 1e-250).all().item()),
        "Premala ili nepozitivna masa legalnog prostora.",
    )
    require(
        bool((probability > 0).all().item()),
        "Model dodeljuje tacno nultu masu posmatranom ishodu.",
    )
    require(
        bool((probability <= partition + 1e-9).all().item()),
        "Masa pojedinacnog ishoda veca od normalizacije.",
    )

    return probability, partition


def nll(model, x, y, k=DRAW_SIZE):
    p, z = quantum_statistics(model, x, y, k)
    return -(torch.log(p) - torch.log(z))


def evaluate(model, x, y):
    require(len(x) > 0, "Prazan segment provere.")
    total = 0.0

    with torch.no_grad():
        for start in range(0, len(x), CHUNK_SIZE):
            stop = start + CHUNK_SIZE
            total += float(nll(model, x[start:stop], y[start:stop]).sum())

    return total / len(x)


def fit(x, y, regularization, epochs, label, validation=None):
    model = QuantumModel()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        foreach=False,
    )

    best_validation = math.inf
    best_epoch = None
    started = time.monotonic()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        training_sum = 0.0

        # Svi delovi ulaze u ISTI gradijent i jedan Adam korak.
        for start in range(0, len(x), CHUNK_SIZE):
            stop = start + CHUNK_SIZE
            losses = nll(model, x[start:stop], y[start:stop])
            training_sum += float(losses.detach().sum())
            (losses.sum() / len(x)).backward()

        penalty = regularization * (
            model.theta.square().mean() + model.edge.square().mean()
        )
        penalty.backward()

        for parameter in model.parameters():
            require(
                parameter.grad is not None
                and bool(torch.isfinite(parameter.grad).all().item()),
                "Neispravan gradijent; trening je zaustavljen.",
            )

        optimizer.step()

        check = epoch % VALIDATE_EVERY == 0 or epoch == epochs

        if check:
            message = (
                f"  {label}: epoha {epoch}/{epochs}, "
                f"train NLL pre koraka={training_sum / len(x):.6f}"
            )

            if validation is not None:
                vx, vy = validation
                score = evaluate(model, vx, vy)
                message += f", validacija NLL={score:.6f}"

                if score < best_validation:
                    best_validation = score
                    best_epoch = epoch

            message += f", vreme={time.monotonic() - started:.0f}s"
            say(message)

    if validation is not None:
        require(best_epoch is not None, "Izbor epohe nije uspeo.")

    return model, best_validation, best_epoch


def build_qiskit(model, x):
    with torch.no_grad():
        a, rx, ry, coupling = [
            item[0].detach().numpy() for item in model.angles(x)
        ]

    circuit = QuantumCircuit(model.n)

    for i in range(model.n):
        circuit.h(i)

    for i in range(model.n):
        circuit.rz(2.0 * float(a[i]), i)

    for i in range(model.n - 1):
        circuit.rzz(2.0 * float(coupling[i]), i, i + 1)

    for i in range(model.n):
        circuit.rx(float(rx[i]), i)
        circuit.ry(float(ry[i]), i)

    return circuit


def amplitude_numpy(a, bits):
    vector = np.ones(2, dtype=np.complex128)
    for i, bit in enumerate(bits):
        vector = vector @ a[i, int(bit)]
    return vector.sum()


def suffix_matrices(a, k):
    """
    B[i,r] sabira sve nastavke od i sa tacno r jedinica.
    Masa podstabla za prefiks v je v @ B[i,r] @ conjugate(v).
    """
    n = len(a)
    b = np.zeros((n + 1, k + 1, 2, 2), dtype=np.complex128)
    b[n, 0] = np.ones((2, 2), dtype=np.complex128)

    for i in range(n - 1, -1, -1):
        m0, m1 = a[i, 0], a[i, 1]

        for r in range(min(k, n - i) + 1):
            value = m0 @ b[i + 1, r] @ m0.conj().T

            if r > 0:
                value = value + m1 @ b[i + 1, r - 1] @ m1.conj().T

            b[i, r] = (value + value.conj().T) / 2.0

    for i in range(n + 1):
        for r in range(k + 1):
            eigenvalues = np.linalg.eigvalsh(b[i, r])
            require(
                float(eigenvalues.min()) >= -1e-9,
                "Neispravna matrica mase podstabla.",
            )

    return b


def normalization_and_marginals(a, k):
    n = len(a)
    b = suffix_matrices(a, k)
    z = float(b[0, k].sum().real)
    require(z > 1e-250 and math.isfinite(z), "Neispravna normalizacija.")

    f = np.zeros((n + 1, k + 1, 2, 2), dtype=np.complex128)
    f[0, 0] = np.ones((2, 2), dtype=np.complex128)

    for i in range(n):
        for used in range(min(k, i) + 1):
            m0, m1 = a[i, 0], a[i, 1]
            f[i + 1, used] += m0.T @ f[i, used] @ m0.conj()

            if used < k:
                f[i + 1, used + 1] += m1.T @ f[i, used] @ m1.conj()

    forward_z = float(f[n, k].sum().real)
    require(
        np.isclose(z, forward_z, rtol=1e-8, atol=1e-13),
        "Napredna i povratna normalizacija se ne slazu.",
    )

    marginals = np.zeros(n, dtype=np.float64)

    for i in range(n):
        m1 = a[i, 1]
        value = 0.0

        for used in range(min(k - 1, i) + 1):
            remaining = k - used - 1
            prefix = m1.T @ f[i, used] @ m1.conj()
            value += float(np.sum(prefix * b[i + 1, remaining]).real)

        marginals[i] = value / z

    require(
        np.all(marginals >= -1e-8) and np.all(marginals <= 1.0 + 1e-8),
        "Neispravne marginalne mase.",
    )
    require(
        np.isclose(marginals.sum(), k, rtol=1e-8, atol=1e-8),
        "Zbir marginalnih masa nije jednak broju izabranih brojeva.",
    )
    return z, marginals, b


@njit(cache=False)
def subtree_mass(v0, v1, matrix):
    value = (
        v0 * matrix[0, 0] * np.conjugate(v0)
        + v0 * matrix[0, 1] * np.conjugate(v1)
        + v1 * matrix[1, 0] * np.conjugate(v0)
        + v1 * matrix[1, 1] * np.conjugate(v1)
    )
    return value.real


@njit(cache=False)
def global_maximum(a, b, k):
    """
    Deterministicki branch-and-bound.
    Ne koristi beam search, slucajne kandidate ili vremensko odsecanje.

    Granica: masa svih nastavaka >= masa bilo kog pojedinacnog nastavka.
    Numericka rezerva cini odsecanje konzervativnijim.
    """
    n = a.shape[0]
    capacity = 2 * n + 4

    si = np.empty(capacity, dtype=np.int64)
    sk = np.empty(capacity, dtype=np.int64)
    sm = np.empty(capacity, dtype=np.int64)
    sv0 = np.empty(capacity, dtype=np.complex128)
    sv1 = np.empty(capacity, dtype=np.complex128)

    top = 1
    si[0], sk[0], sm[0] = 0, k, 0
    sv0[0], sv1[0] = 1.0 + 0j, 1.0 + 0j

    root_mass = subtree_mass(1.0 + 0j, 1.0 + 0j, b[0, k])
    numerical_margin = abs(root_mass) * 1e-10

    best = -1.0
    best_mask = np.int64(0)
    visited = 0
    leaves = 0

    while top > 0:
        top -= 1
        i, remaining, mask = si[top], sk[top], sm[top]
        v0, v1 = sv0[top], sv1[top]
        visited += 1

        if remaining < 0 or remaining > n - i:
            continue

        upper = subtree_mass(v0, v1, b[i, remaining])
        if upper + numerical_margin < best:
            continue

        if i == n:
            value = abs(v0 + v1) ** 2
            leaves += 1

            if value > best or (value == best and mask < best_mask):
                best, best_mask = value, mask

            continue

        w00 = v0 * a[i, 0, 0, 0] + v1 * a[i, 0, 1, 0]
        w01 = v0 * a[i, 0, 0, 1] + v1 * a[i, 0, 1, 1]
        w10 = v0 * a[i, 1, 0, 0] + v1 * a[i, 1, 1, 0]
        w11 = v0 * a[i, 1, 0, 1] + v1 * a[i, 1, 1, 1]

        legal0 = remaining <= n - i - 1
        legal1 = remaining > 0

        upper0 = -1.0
        upper1 = -1.0

        if legal0:
            upper0 = subtree_mass(w00, w01, b[i + 1, remaining])
        if legal1:
            upper1 = subtree_mass(w10, w11, b[i + 1, remaining - 1])

        # Slabije podstablo stavljamo prvo: jace se obradjuje prvo.
        first = 0 if upper0 <= upper1 else 1

        for step in range(2):
            bit = first if step == 0 else 1 - first

            if bit == 0 and legal0:
                si[top], sk[top], sm[top] = i + 1, remaining, mask
                sv0[top], sv1[top] = w00, w01
                top += 1
            elif bit == 1 and legal1:
                si[top], sk[top] = i + 1, remaining - 1
                sm[top] = mask | (np.int64(1) << i)
                sv0[top], sv1[top] = w10, w11
                top += 1

    return best, best_mask, visited, leaves


def verify_aer(model, x, bitstrings):
    circuit = build_qiskit(model, x)
    indices = [
        sum(int(bit) << i for i, bit in enumerate(bits))
        for bits in bitstrings
    ]

    circuit.save_amplitudes(indices)

    simulator = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_truncation_threshold=0.0,
        max_parallel_threads=1,
    )

    # Kolo nema measure/reset/noise instrukcije.
    # Jedan prolaz simulatora cuva amplitude; ne uzorkuje ishode.
    result = simulator.run(circuit, shots=1).result()
    require(result.success, f"Qiskit Aer nije uspeo: {result.status}")

    amplitudes = np.asarray(
        result.data(0)["amplitudes"], dtype=np.complex128
    )

    with torch.no_grad():
        a = model.matrices(x)[0].numpy()

    expected = np.asarray(
        [amplitude_numpy(a, bits) for bits in bitstrings],
        dtype=np.complex128,
    )

    require(
        np.allclose(amplitudes, expected, rtol=1e-7, atol=1e-11),
        "Aer i amplitudna kontrakcija se ne slazu.",
    )


def self_checks():
    say("SAMOPROVERE: amplitude, normalizacija, maksimum i gradijenti...")

    n = 6
    model = QuantumModel(n=n)
    x = torch.tensor(
        [[[1.0 if (i + j) % 3 == 0 else -1.0
           for j in range(WINDOW)] for i in range(n)]],
        dtype=REAL,
    )

    with torch.no_grad():
        a = model.matrices(x)[0].numpy()

    state = np.asarray(Statevector.from_instruction(build_qiskit(model, x)))
    bits = np.asarray(
        [[(index >> i) & 1 for i in range(n)]
         for index in range(1 << n)],
        dtype=np.int64,
    )
    contracted = np.asarray([amplitude_numpy(a, row) for row in bits])

    require(
        np.allclose(state, contracted, rtol=1e-9, atol=1e-11),
        "Samoprovera: Qiskit statevector i kontrakcija se ne slazu.",
    )
    require(
        np.isclose(np.sum(np.abs(contracted) ** 2), 1.0, atol=1e-10),
        "Samoprovera: kvantno stanje nije normalizovano.",
    )

    probabilities = np.abs(state) ** 2
    counts = bits.sum(axis=1)

    # Ukljucuje granicne slucajeve k=0 i k=n.
    for k in range(n + 1):
        b = suffix_matrices(a, k)
        z = float(b[0, k].sum().real)
        exact_z = float(probabilities[counts == k].sum())

        require(
            np.isclose(z, exact_z, rtol=1e-8, atol=1e-12),
            f"Samoprovera normalizacije nije prosla za k={k}.",
        )

        best, mask, _, _ = global_maximum(a, b, k)
        exact_best = float(probabilities[counts == k].max())

        require(
            np.isclose(best, exact_best, rtol=1e-8, atol=1e-12),
            f"Samoprovera maksimuma nije prosla za k={k}.",
        )
        require(
            int(mask).bit_count() == k,
            "Samoprovera: maksimum nema ispravnu kardinalnost.",
        )

    k = 2
    z, marginals, _ = normalization_and_marginals(a, k)
    exact_marginals = (
        probabilities[counts == k, None] * bits[counts == k]
    ).sum(axis=0) / z

    require(
        np.allclose(marginals, exact_marginals, atol=1e-9),
        "Samoprovera marginalnih masa nije prosla.",
    )

    y = torch.tensor([[1, 0, 0, 1, 0, 0]], dtype=torch.long)
    loss = nll(model, x, y, k).mean()
    loss.backward()

    eps = 1e-6
    for parameter, index in (
        (model.theta, (0, 0, 0)),
        (model.edge, (0, 0)),
    ):
        analytic = float(parameter.grad[index])
        original = float(parameter[index].detach())

        with torch.no_grad():
            parameter[index] = original + eps
            plus = float(nll(model, x, y, k).mean())
            parameter[index] = original - eps
            minus = float(nll(model, x, y, k).mean())
            parameter[index] = original

        numerical = (plus - minus) / (2 * eps)
        require(
            np.isclose(analytic, numerical, rtol=2e-4, atol=2e-6),
            "Samoprovera izvoda kvantnih parametara nije prosla.",
        )

    verify_aer(model, x, [bits[3], bits[17], bits[41]])
    say("SAMOPROVERE PROSLE u ovom izvrsavanju.")


def longest_run(numbers):
    longest = current = 1
    for left, right in zip(numbers, numbers[1:]):
        current = current + 1 if right == left + 1 else 1
        longest = max(longest, current)
    return longest


def process_file(filename, draws, binary, digest):
    say("\n" + "=" * 72)
    say(Path(filename).name)
    say(f"Redova: {len(draws)}; SHA256 sadrzaja: {digest}")

    x, y, next_x = make_samples(binary)
    total = len(x)
    train_end = int(0.70 * total)
    validation_end = int(0.85 * total)

    require(
        0 < train_end < validation_end < total,
        "Neispravna hronoloska podela.",
    )

    say(
        f"Prelaza: {total}; trening={train_end}, "
        f"validacija={validation_end - train_end}, "
        f"test={total - validation_end}."
    )
    say(
        "Prva tri kola sluze kao kontekst prvog cilja; "
        "nijedan kasniji prelaz nije izostavljen."
    )

    candidates = []

    for regularization in REGULARIZATIONS:
        _, score, epoch = fit(
            x[:train_end],
            y[:train_end],
            regularization,
            MAX_EPOCHS,
            label=f"izbor lambda={regularization}",
            validation=(
                x[train_end:validation_end],
                y[train_end:validation_end],
            ),
        )
        candidates.append((score, regularization, epoch))

    # Test se ne koristi za izbor bilo kog kandidata.
    validation_score, regularization, epochs = min(
        candidates, key=lambda item: (item[0], item[1], item[2])
    )

    say(
        f"IZBOR VALIDACIJOM: lambda={regularization}, epohe={epochs}, "
        f"validacija NLL={validation_score:.6f}."
    )

    evaluation_model, _, _ = fit(
        x[:validation_end],
        y[:validation_end],
        regularization,
        epochs,
        label="ucenje pre testa",
    )

    test_score = evaluate(
        evaluation_model, x[validation_end:], y[validation_end:]
    )
    say(f"ODVOJEN TEST: srednji NLL cele kombinacije={test_score:.6f}.")
    say("Manji NLL znaci vecu masu stvarno izvučenih kombinacija.")

    # Dijagnostika zavisnosti od vremenskog konteksta.
    # Ne koristi se za ponovno biranje parametara.
    neutral_test_score = evaluate(
        evaluation_model,
        torch.zeros_like(x[validation_end:]),
        y[validation_end:],
    )
    history_gain = neutral_test_score - test_score

    say(
        "TEST, uklanjanje istorijskog ulaza: "
        f"NLL={neutral_test_score:.6f}; "
        f"razlika neutralno-minus-stvarno={history_gain:+.6f}."
    )

    if history_gain <= 0:
        say(
            "PROVERA MODELA: na ovom testu stvarni vremenski kontekst "
            "nije poboljsao NLL u odnosu na neutralisan kontekst."
        )

    del evaluation_model

    say(f"ZAVRSNO UCENJE: svih {total} istorijskih prelaza.")
    final_model, _, _ = fit(
        x,
        y,
        regularization,
        epochs,
        label="cela istorija",
    )

    with torch.no_grad():
        a = final_model.matrices(next_x)[0].numpy()
        neutral_a = final_model.matrices(
            torch.zeros_like(next_x)
        )[0].numpy()

    z, marginals, suffix = normalization_and_marginals(a, DRAW_SIZE)
    _, neutral_marginals, _ = normalization_and_marginals(
        neutral_a, DRAW_SIZE
    )

    sensitivity = float(np.max(np.abs(marginals - neutral_marginals)))
    say(f"NEXT: osetljivost marginala na kontekst={sensitivity:.8f}.")

    if sensitivity < 1e-6:
        say(
            "PROVERA MODELA: slaba osetljivost marginala na istorijski ulaz. "
            "Ovo samo po sebi ne dokazuje jednakost zajednickih raspodela."
        )

    say(
        "GLOBALNA PRETRAGA maksimuma nad "
        f"{math.comb(N_NUMBERS, DRAW_SIZE):,} legalnih kombinacija. "
        "Bez skracene liste kandidata."
    )
    started = time.monotonic()
    best, mask, visited, leaves = global_maximum(a, suffix, DRAW_SIZE)

    require(best > 0 and math.isfinite(best), "Maksimum nije ispravan.")

    next_bits = np.asarray(
        [(int(mask) >> i) & 1 for i in range(N_NUMBERS)],
        dtype=np.int64,
    )
    next_numbers = (np.flatnonzero(next_bits) + 1).tolist()

    require(
        len(next_numbers) == DRAW_SIZE
        and len(set(next_numbers)) == DRAW_SIZE
        and all(1 <= value <= N_NUMBERS for value in next_numbers),
        "NEXT nije legalna kombinacija.",
    )

    direct = abs(amplitude_numpy(a, next_bits)) ** 2
    require(
        np.isclose(best, direct, rtol=1e-8, atol=1e-13),
        "Masa maksimuma nije jednaka direktno izracunatoj masi.",
    )

    # Nezavisna provera zavrsnog 39-kubitnog kola u Qiskit Aer-u.
    # Proveravaju se NEXT i dve stvarne kombinacije, bez uzorkovanja.
    verify_aer(
        final_model,
        next_x,
        [
            next_bits,
            binary[-1].astype(np.int64),
            binary[0].astype(np.int64),
        ],
    )

    model_mass = best / z
    require(
        0 < model_mass <= 1.0 + 1e-8,
        "Neispravna normalizovana masa NEXT kombinacije.",
    )

    run = longest_run(next_numbers)
    span = next_numbers[-1] - next_numbers[0]
    historical_spans = draws[:, -1] - draws[:, 0]
    low_span = float(np.quantile(historical_spans, 0.01))
    repetitions = int(np.all(
        draws == np.asarray(next_numbers)[None, :], axis=1
    ).sum())

    say(
        f"Pretraga zavrsena za {time.monotonic() - started:.1f}s; "
        f"posecenih cvorova={visited:,}; izracunatih listova={leaves:,}."
    )
    say("Qiskit Aer: zavrsne amplitude se slazu sa kontrakcijom.")
    say("NEXT: " + ", ".join(map(str, next_numbers)))
    say(
        f"Masa NEXT u naucenoj raspodeli: {model_mass:.12g}. "
        "To je izlaz modela, ne empirijski potvrdjena verovatnoca."
    )

    say(
        f"Dijagnostika: najduzi uzastopni niz={run}; "
        f"raspon={span}; prethodnih identicnih kombinacija={repetitions}."
    )

    alerts = []

    if run >= 5:
        alerts.append("najmanje pet uzastopnih brojeva")
    if span <= low_span:
        alerts.append("raspon u donjih 1% istorijskih raspona")
    if repetitions > 0:
        alerts.append("kombinacija se vec pojavila u istoriji")

    if alerts:
        say("PROVERA MODELA: " + "; ".join(alerts) + ".")
        say(
            "Rezultat nije filtriran ni promenjen. "
            "Nije oznacen kao potvrdjeno kvalitetna prognoza."
        )

    parameters = np.concatenate([
        final_model.theta.detach().numpy().ravel(),
        final_model.edge.detach().numpy().ravel(),
    ])
    parameter_digest = hashlib.sha256(parameters.tobytes()).hexdigest()

    return {
        "file": filename,
        "numbers": tuple(next_numbers),
        "data_hash": digest,
        "parameter_hash": parameter_digest,
        "rows": len(draws),
        "sensitivity": sensitivity,
        "test_nll": test_score,
        "model_mass": model_mass,
    }


def compare_results(results):
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left, right = results[i], results[j]

            if left["numbers"] != right["numbers"]:
                continue

            say("\nPROVERA: dva CSV-a dala su istu NEXT kombinaciju.")
            say(f"  {Path(left['file']).name}")
            say(f"  {Path(right['file']).name}")
            say(
                f"  Isti ceo ulaz: "
                f"{left['data_hash'] == right['data_hash']}; "
                f"isti zavrsni parametri: "
                f"{left['parameter_hash'] == right['parameter_hash']}."
            )
            say(
                f"  Redova: {left['rows']} / {right['rows']}; "
                f"osetljivost na kontekst: "
                f"{left['sensitivity']:.8f} / {right['sensitivity']:.8f}."
            )
            say(
                "  Podudaranje zahteva dalju proveru; "
                "kombinacije nisu menjane radi razlikovanja."
            )


def main():
    say("QCMRF LOTО 7/39 — deterministicka simulacija")
    say("Bez uzorkovanja, mesanja redova i automatskog menjanja CSV-a.")
    say(
        "Veze modela cine lanac 1–2–...–39; "
        "model nema nezavisnu kapiju za svaki moguci par brojeva."
    )

    # Sva tri ulaza proveravamo pre pocetka bilo kog treninga.
    loaded = []
    for filename in FILES:
        draws, binary, digest = read_draws(filename)
        loaded.append((filename, draws, binary, digest))
        say(f"ULAZ OK: {Path(filename).name}: {len(draws)} redova.")

    self_checks()

    results = []
    failures = []

    for filename, draws, binary, digest in loaded:
        try:
            result = process_file(filename, draws, binary, digest)
            results.append(result)
        except Exception as exc:
            failures.append((filename, str(exc)))
            say(f"\nGRESKA ZA {Path(filename).name}: {exc}")
            say("Za ovaj CSV nema potvrdjenog NEXT izlaza; nema zamene.")

    compare_results(results)

    say("\n" + "=" * 72)
    say("ZAVRSNI IZLAZI")

    for result in results:
        say(
            f"{Path(result['file']).name}\n"
            f"  NEXT: {', '.join(map(str, result['numbers']))}\n"
            f"  Odvojen test NLL: {result['test_nll']:.6f}"
        )

    for filename, reason in failures:
        say(f"{Path(filename).name}\n  NEUSPEH: {reason}")

    if failures:
        return 1

    say(
        "Sva tri CSV-a obradjena zasebno. "
        "Numericka ispravnost nije potvrda prediktivnog kvaliteta."
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nPrekinuto. Nedovrsena pretraga nije potvrda maksimuma.")
        sys.exit(130)
    except Exception as exc:
        say(f"\nPROGRAM ZAUSTAVLJEN: {exc}")
        say("Nema izmisljene kombinacije niti rezervnog algoritma.")
        sys.exit(1)



"""
QCMRF LOTO 7/39 — deterministicka simulacija
Bez uzorkovanja, mesanja redova i automatskog menjanja CSV-a.
Veze modela cine lanac 1-2-...-39; model nema nezavisnu kapiju za svaki moguci par brojeva.
ULAZ OK: loto7_4706_k84.csv: 4706 redova.
ULAZ OK: loto7_4706_k84_loto_2975.csv: 2975 redova.
ULAZ OK: loto7_4706_k84_loto_plus_1731.csv: 1731 redova.
SAMOPROVERE: amplitude, normalizacija, maksimum i gradijenti...
SAMOPROVERE PROSLE u ovom izvrsavanju.

========================================================================


loto7_4706_k84.csv
Redova: 4706; SHA256 sadrzaja: d4ba4f6387be8e57db1c83439781a28784edd7618925afc604b26f6f8e5f3b65
Prelaza: 4703; trening=3292, validacija=705, test=706.
Prva tri kola sluze kao kontekst prvog cilja; nijedan kasniji prelaz nije izostavljen.
  izbor lambda=0.001: epoha 10/80, train NLL pre koraka=16.660794, validacija NLL=16.701921, vreme=6s
  izbor lambda=0.001: epoha 20/80, train NLL pre koraka=16.562788, validacija NLL=16.628947, vreme=11s
  izbor lambda=0.001: epoha 30/80, train NLL pre koraka=16.531935, validacija NLL=16.590047, vreme=17s
  izbor lambda=0.001: epoha 40/80, train NLL pre koraka=16.511211, validacija NLL=16.576642, vreme=22s
  izbor lambda=0.001: epoha 50/80, train NLL pre koraka=16.500268, validacija NLL=16.581171, vreme=28s
  izbor lambda=0.001: epoha 60/80, train NLL pre koraka=16.492986, validacija NLL=16.586974, vreme=33s
  izbor lambda=0.001: epoha 70/80, train NLL pre koraka=16.486783, validacija NLL=16.592665, vreme=39s
  izbor lambda=0.001: epoha 80/80, train NLL pre koraka=16.482577, validacija NLL=16.601419, vreme=44s
  izbor lambda=0.01: epoha 10/80, train NLL pre koraka=16.660776, validacija NLL=16.701895, vreme=6s
  izbor lambda=0.01: epoha 20/80, train NLL pre koraka=16.562777, validacija NLL=16.628916, vreme=11s
  izbor lambda=0.01: epoha 30/80, train NLL pre koraka=16.531922, validacija NLL=16.590008, vreme=17s
  izbor lambda=0.01: epoha 40/80, train NLL pre koraka=16.511219, validacija NLL=16.576613, vreme=22s
  izbor lambda=0.01: epoha 50/80, train NLL pre koraka=16.500291, validacija NLL=16.581137, vreme=28s
  izbor lambda=0.01: epoha 60/80, train NLL pre koraka=16.493015, validacija NLL=16.586922, vreme=33s
  izbor lambda=0.01: epoha 70/80, train NLL pre koraka=16.486810, validacija NLL=16.592565, vreme=39s
  izbor lambda=0.01: epoha 80/80, train NLL pre koraka=16.482601, validacija NLL=16.601300, vreme=45s
IZBOR VALIDACIJOM: lambda=0.01, epohe=40, validacija NLL=16.576613.
  ucenje pre testa: epoha 10/40, train NLL pre koraka=16.667432, vreme=7s
  ucenje pre testa: epoha 20/40, train NLL pre koraka=16.566600, vreme=14s
  ucenje pre testa: epoha 30/40, train NLL pre koraka=16.536940, vreme=20s
  ucenje pre testa: epoha 40/40, train NLL pre koraka=16.517697, vreme=27s
ODVOJEN TEST: srednji NLL cele kombinacije=16.576644.
Manji NLL znaci vecu masu stvarno izvučenih kombinacija.
TEST, uklanjanje istorijskog ulaza: NLL=16.573725; razlika neutralno-minus-stvarno=-0.002919.
PROVERA MODELA: na ovom testu stvarni vremenski kontekst nije poboljsao NLL u odnosu na neutralisan kontekst.
ZAVRSNO UCENJE: svih 4703 istorijskih prelaza.
  cela istorija: epoha 10/40, train NLL pre koraka=16.670568, vreme=8s
  cela istorija: epoha 20/40, train NLL pre koraka=16.570837, vreme=16s
  cela istorija: epoha 30/40, train NLL pre koraka=16.542072, vreme=24s
  cela istorija: epoha 40/40, train NLL pre koraka=16.523291, vreme=32s
NEXT: osetljivost marginala na kontekst=0.02836380.
GLOBALNA PRETRAGA maksimuma nad 15,380,937 legalnih kombinacija. Bez skracene liste kandidata.
Pretraga zavrsena za 0.4s; posecenih cvorova=24,757,399; izracunatih listova=35.
Qiskit Aer: zavrsne amplitude se slazu sa kontrakcijom.
NEXT: 8, 11, 22, 25, 33, 34, 35
Masa NEXT u naucenoj raspodeli: 1.78868813599e-07. To je izlaz modela, ne empirijski potvrdjena verovatnoca.
Dijagnostika: najduzi uzastopni niz=3; raspon=27; prethodnih identicnih kombinacija=0.

========================================================================



loto7_4706_k84_loto_2975.csv
Redova: 2975; SHA256 sadrzaja: 83c607c990cf2f607470e4ce202f0e8f2c973da357ab61ef9cf3b610a892159e
Prelaza: 2972; trening=2080, validacija=446, test=446.
Prva tri kola sluze kao kontekst prvog cilja; nijedan kasniji prelaz nije izostavljen.
  izbor lambda=0.001: epoha 10/80, train NLL pre koraka=16.648751, validacija NLL=16.707970, vreme=4s
  izbor lambda=0.001: epoha 20/80, train NLL pre koraka=16.550891, validacija NLL=16.639175, vreme=7s
  izbor lambda=0.001: epoha 30/80, train NLL pre koraka=16.517994, validacija NLL=16.607456, vreme=11s
  izbor lambda=0.001: epoha 40/80, train NLL pre koraka=16.494016, validacija NLL=16.582472, vreme=15s
  izbor lambda=0.001: epoha 50/80, train NLL pre koraka=16.479646, validacija NLL=16.597134, vreme=18s
  izbor lambda=0.001: epoha 60/80, train NLL pre koraka=16.469948, validacija NLL=16.611999, vreme=22s
  izbor lambda=0.001: epoha 70/80, train NLL pre koraka=16.462175, validacija NLL=16.613632, vreme=25s
  izbor lambda=0.001: epoha 80/80, train NLL pre koraka=16.456517, validacija NLL=16.621155, vreme=29s
  izbor lambda=0.01: epoha 10/80, train NLL pre koraka=16.648732, validacija NLL=16.707939, vreme=4s
  izbor lambda=0.01: epoha 20/80, train NLL pre koraka=16.550881, validacija NLL=16.639131, vreme=7s
  izbor lambda=0.01: epoha 30/80, train NLL pre koraka=16.517988, validacija NLL=16.607392, vreme=11s
  izbor lambda=0.01: epoha 40/80, train NLL pre koraka=16.494029, validacija NLL=16.582395, vreme=15s
  izbor lambda=0.01: epoha 50/80, train NLL pre koraka=16.479672, validacija NLL=16.597020, vreme=18s
  izbor lambda=0.01: epoha 60/80, train NLL pre koraka=16.469978, validacija NLL=16.611852, vreme=22s
  izbor lambda=0.01: epoha 70/80, train NLL pre koraka=16.462203, validacija NLL=16.613465, vreme=26s
  izbor lambda=0.01: epoha 80/80, train NLL pre koraka=16.456539, validacija NLL=16.620948, vreme=29s
IZBOR VALIDACIJOM: lambda=0.01, epohe=40, validacija NLL=16.582395.
  ucenje pre testa: epoha 10/40, train NLL pre koraka=16.654720, vreme=4s
  ucenje pre testa: epoha 20/40, train NLL pre koraka=16.556257, vreme=9s
  ucenje pre testa: epoha 30/40, train NLL pre koraka=16.524147, vreme=13s
  ucenje pre testa: epoha 40/40, train NLL pre koraka=16.502715, vreme=17s
ODVOJEN TEST: srednji NLL cele kombinacije=16.601151.
Manji NLL znaci vecu masu stvarno izvučenih kombinacija.
TEST, uklanjanje istorijskog ulaza: NLL=16.575395; razlika neutralno-minus-stvarno=-0.025756.
PROVERA MODELA: na ovom testu stvarni vremenski kontekst nije poboljsao NLL u odnosu na neutralisan kontekst.
ZAVRSNO UCENJE: svih 2972 istorijskih prelaza.
  cela istorija: epoha 10/40, train NLL pre koraka=16.660299, vreme=5s
  cela istorija: epoha 20/40, train NLL pre koraka=16.563048, vreme=10s
  cela istorija: epoha 30/40, train NLL pre koraka=16.530647, vreme=15s
  cela istorija: epoha 40/40, train NLL pre koraka=16.510302, vreme=21s
NEXT: osetljivost marginala na kontekst=0.04506601.
GLOBALNA PRETRAGA maksimuma nad 15,380,937 legalnih kombinacija. Bez skracene liste kandidata.
Pretraga zavrsena za 0.4s; posecenih cvorova=22,585,263; izracunatih listova=30.
Qiskit Aer: zavrsne amplitude se slazu sa kontrakcijom.
NEXT: 3, 10, 18, 21, 22, 23, 35
Masa NEXT u naucenoj raspodeli: 2.02435689796e-07. To je izlaz modela, ne empirijski potvrdjena verovatnoca.
Dijagnostika: najduzi uzastopni niz=3; raspon=32; prethodnih identicnih kombinacija=0.

========================================================================



loto7_4706_k84_loto_2975.csv
Redova: 2975; SHA256 sadrzaja: 83c607c990cf2f607470e4ce202f0e8f2c973da357ab61ef9cf3b610a892159e
Prelaza: 2972; trening=2080, validacija=446, test=446.
Prva tri kola sluze kao kontekst prvog cilja; nijedan kasniji prelaz nije izostavljen.
  izbor lambda=0.001: epoha 10/80, train NLL pre koraka=16.648751, validacija NLL=16.707970, vreme=4s
  izbor lambda=0.001: epoha 20/80, train NLL pre koraka=16.550891, validacija NLL=16.639175, vreme=7s
  izbor lambda=0.001: epoha 30/80, train NLL pre koraka=16.517994, validacija NLL=16.607456, vreme=11s
  izbor lambda=0.001: epoha 40/80, train NLL pre koraka=16.494016, validacija NLL=16.582472, vreme=15s
  izbor lambda=0.001: epoha 50/80, train NLL pre koraka=16.479646, validacija NLL=16.597134, vreme=18s
  izbor lambda=0.001: epoha 60/80, train NLL pre koraka=16.469948, validacija NLL=16.611999, vreme=22s
  izbor lambda=0.001: epoha 70/80, train NLL pre koraka=16.462175, validacija NLL=16.613632, vreme=25s
  izbor lambda=0.001: epoha 80/80, train NLL pre koraka=16.456517, validacija NLL=16.621155, vreme=29s
  izbor lambda=0.01: epoha 10/80, train NLL pre koraka=16.648732, validacija NLL=16.707939, vreme=4s
  izbor lambda=0.01: epoha 20/80, train NLL pre koraka=16.550881, validacija NLL=16.639131, vreme=7s
  izbor lambda=0.01: epoha 30/80, train NLL pre koraka=16.517988, validacija NLL=16.607392, vreme=11s
  izbor lambda=0.01: epoha 40/80, train NLL pre koraka=16.494029, validacija NLL=16.582395, vreme=15s
  izbor lambda=0.01: epoha 50/80, train NLL pre koraka=16.479672, validacija NLL=16.597020, vreme=18s
  izbor lambda=0.01: epoha 60/80, train NLL pre koraka=16.469978, validacija NLL=16.611852, vreme=22s
  izbor lambda=0.01: epoha 70/80, train NLL pre koraka=16.462203, validacija NLL=16.613465, vreme=26s
  izbor lambda=0.01: epoha 80/80, train NLL pre koraka=16.456539, validacija NLL=16.620948, vreme=29s
IZBOR VALIDACIJOM: lambda=0.01, epohe=40, validacija NLL=16.582395.
  ucenje pre testa: epoha 10/40, train NLL pre koraka=16.654720, vreme=4s
  ucenje pre testa: epoha 20/40, train NLL pre koraka=16.556257, vreme=9s
  ucenje pre testa: epoha 30/40, train NLL pre koraka=16.524147, vreme=13s
  ucenje pre testa: epoha 40/40, train NLL pre koraka=16.502715, vreme=17s
ODVOJEN TEST: srednji NLL cele kombinacije=16.601151.
Manji NLL znaci vecu masu stvarno izvučenih kombinacija.
TEST, uklanjanje istorijskog ulaza: NLL=16.575395; razlika neutralno-minus-stvarno=-0.025756.
PROVERA MODELA: na ovom testu stvarni vremenski kontekst nije poboljsao NLL u odnosu na neutralisan kontekst.
ZAVRSNO UCENJE: svih 2972 istorijskih prelaza.
  cela istorija: epoha 10/40, train NLL pre koraka=16.660299, vreme=5s
  cela istorija: epoha 20/40, train NLL pre koraka=16.563048, vreme=10s
  cela istorija: epoha 30/40, train NLL pre koraka=16.530647, vreme=15s
  cela istorija: epoha 40/40, train NLL pre koraka=16.510302, vreme=21s
NEXT: osetljivost marginala na kontekst=0.04506601.
GLOBALNA PRETRAGA maksimuma nad 15,380,937 legalnih kombinacija. Bez skracene liste kandidata.
Pretraga zavrsena za 0.4s; posecenih cvorova=22,585,263; izracunatih listova=30.
Qiskit Aer: zavrsne amplitude se slazu sa kontrakcijom.
NEXT: 3, 10, 18, 21, 22, 23, 35
Masa NEXT u naucenoj raspodeli: 2.02435689796e-07. To je izlaz modela, ne empirijski potvrdjena verovatnoca.
Dijagnostika: najduzi uzastopni niz=3; raspon=32; prethodnih identicnih kombinacija=0.

========================================================================



loto7_4706_k84_loto_plus_1731.csv
Redova: 1731; SHA256 sadrzaja: b2aa6a5c6c90a2cda751ca57aea92d67b4df4eedb60176f7821a0f148733de86
Prelaza: 1728; trening=1209, validacija=259, test=260.
Prva tri kola sluze kao kontekst prvog cilja; nijedan kasniji prelaz nije izostavljen.
  izbor lambda=0.001: epoha 10/80, train NLL pre koraka=16.598643, validacija NLL=16.678320, vreme=2s
  izbor lambda=0.001: epoha 20/80, train NLL pre koraka=16.497795, validacija NLL=16.667774, vreme=4s
  izbor lambda=0.001: epoha 30/80, train NLL pre koraka=16.438773, validacija NLL=16.657378, vreme=6s
  izbor lambda=0.001: epoha 40/80, train NLL pre koraka=16.401495, validacija NLL=16.688241, vreme=9s
  izbor lambda=0.001: epoha 50/80, train NLL pre koraka=16.379558, validacija NLL=16.701042, vreme=11s
  izbor lambda=0.001: epoha 60/80, train NLL pre koraka=16.361574, validacija NLL=16.718301, vreme=13s
  izbor lambda=0.001: epoha 70/80, train NLL pre koraka=16.348094, validacija NLL=16.732267, vreme=15s
  izbor lambda=0.001: epoha 80/80, train NLL pre koraka=16.336960, validacija NLL=16.751343, vreme=17s
  izbor lambda=0.01: epoha 10/80, train NLL pre koraka=16.598623, validacija NLL=16.678279, vreme=2s
  izbor lambda=0.01: epoha 20/80, train NLL pre koraka=16.497794, validacija NLL=16.667728, vreme=4s
  izbor lambda=0.01: epoha 30/80, train NLL pre koraka=16.438781, validacija NLL=16.657274, vreme=6s
  izbor lambda=0.01: epoha 40/80, train NLL pre koraka=16.401518, validacija NLL=16.688091, vreme=9s
  izbor lambda=0.01: epoha 50/80, train NLL pre koraka=16.379595, validacija NLL=16.700855, vreme=11s
  izbor lambda=0.01: epoha 60/80, train NLL pre koraka=16.361620, validacija NLL=16.718052, vreme=13s
  izbor lambda=0.01: epoha 70/80, train NLL pre koraka=16.348149, validacija NLL=16.731985, vreme=15s
  izbor lambda=0.01: epoha 80/80, train NLL pre koraka=16.337015, validacija NLL=16.750994, vreme=17s
IZBOR VALIDACIJOM: lambda=0.01, epohe=30, validacija NLL=16.657274.
  ucenje pre testa: epoha 10/30, train NLL pre koraka=16.607579, vreme=3s
  ucenje pre testa: epoha 20/30, train NLL pre koraka=16.513664, vreme=5s
  ucenje pre testa: epoha 30/30, train NLL pre koraka=16.459477, vreme=8s
ODVOJEN TEST: srednji NLL cele kombinacije=16.635898.
Manji NLL znaci vecu masu stvarno izvučenih kombinacija.
TEST, uklanjanje istorijskog ulaza: NLL=16.586770; razlika neutralno-minus-stvarno=-0.049128.
PROVERA MODELA: na ovom testu stvarni vremenski kontekst nije poboljsao NLL u odnosu na neutralisan kontekst.
ZAVRSNO UCENJE: svih 1728 istorijskih prelaza.
  cela istorija: epoha 10/30, train NLL pre koraka=16.618946, vreme=3s
  cela istorija: epoha 20/30, train NLL pre koraka=16.522314, vreme=6s
  cela istorija: epoha 30/30, train NLL pre koraka=16.472156, vreme=9s
NEXT: osetljivost marginala na kontekst=0.04377715.
GLOBALNA PRETRAGA maksimuma nad 15,380,937 legalnih kombinacija. Bez skracene liste kandidata.
Pretraga zavrsena za 0.3s; posecenih cvorova=19,664,419; izracunatih listova=22.
Qiskit Aer: zavrsne amplitude se slazu sa kontrakcijom.
NEXT: 5, 6, 7, 11, 23, 26, 38
Masa NEXT u naucenoj raspodeli: 3.03969030914e-07. To je izlaz modela, ne empirijski potvrdjena verovatnoca.
Dijagnostika: najduzi uzastopni niz=3; raspon=33; prethodnih identicnih kombinacija=0.

========================================================================


ZAVRSNI IZLAZI

loto7_4706_k84.csv
  NEXT: 8, 11, 22, 25, 33, 34, 35
  Odvojen test NLL: 16.576644
loto7_4706_k84_loto_2975.csv
  NEXT: 3, 10, 18, 21, 22, 23, 35
  Odvojen test NLL: 16.601151
loto7_4706_k84_loto_plus_1731.csv
  NEXT: 5, 6, 7, 11, 23, 26, 38
  Odvojen test NLL: 16.635898

Sva tri CSV-a obradjena zasebno. 
Numericka ispravnost nije potvrda prediktivnog kvaliteta.
"""



"""
Quantum Circuit Markov Random Field — QCMRF  
Rad objavljen 17. juna 2026. Prvi preprint je iz 2024.

Osnova je kvantno kolo koje uči zajedničku raspodelu, 
uključujući zavisnosti između promenljivih, umesto rangiranja učestalosti pojedinačnih brojeva.

Adaptacija:
- prethodna kola uslovljavaju amplitude sledeće kombinacije;
- izlaz predstavlja sedam različitih brojeva 1-39;
- svaki CSV učim zasebno, uz hronološku proveru i završno učenje na celoj istoriji;
- deterministička simulacija, bez uzorkovanja i kozmetičkih filtera.

Klasični deterministički optimizator i klasični izbor maksimuma amplituda, bez klasičnog ML-a. 

Proverio sam izvornu konstrukciju QCMRF-a; autori trening rade u PennyLane-u, 
pa će moja verzija biti adaptacija u Qiskit-u, sa jasno označenim izmenama.

Za simulaciju koristim tačan matrični prikaz QCMRF kola na lancu, 
da ne skladištimo svih 2^39 amplituda. To ograničava veze u modelu. 
Normalizacija obuhvata sve legalne kombinacije, 
a pretraga NEXT mora završiti proveru maksimuma; 
u suprotnom program neće prijaviti približan rezultat kao potvrđen.


Searched the web for https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.library.save_amplitudes.html


Program pre učenja proverava da li se matrične amplitude slažu sa Qiskit-om, 
da li se raspodela nad legalnim kombinacijama normalizuje 
i da li pretraga nalazi isti maksimum kao potpuna enumeracija na malom primeru. 
Te provere se izvršavaju pri pokretanju modela.
U testu se meri verovatnoća stvarno izvučenih celih kombinacija. 
Grupisanje, dugački uzastopni nizovi i iste NEXT kombinacije biće označeni za proveru, 
bez menjanja rezultata.
Ugrađene provere izvršavaju se pre treninga.
Trening i potpuna pretraga maksimuma mogu potrajati.

Ovo je moja uslovna QCMRF adaptacija na lancu od 39 kubita, sa klasičnom determinističkom optimizacijom. 
PyTorch računa izvode kvantne simulacije; nema klasičnog neuronskog regresora. 
Qiskit proverava amplitude. 
Ograničenje na lanac smanjuje računski trošak, ali ograničava strukturu modela. 

Osnova: QCMRF rad.
Potrebni paketi: numpy, torch, numba, qiskit, qiskit-aer. 
"""
