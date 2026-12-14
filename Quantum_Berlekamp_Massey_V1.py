# Quantum_Berlekamp_Massey 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantum Berlekamp-Massey V1
Loto 7/39

OSNOVNA IDEJA

    Berlekamp-Massey pronalazi najkraći linearni registar
    sa povratnom spregom koji reprodukuje poznati binarni niz.

    Sve operacije rekurzije izvršavaju se u GF(2).
    Sabiranje je XOR.

    Za svaki istorijski prelaz:

        1. Predviđanje narednog bita.
        2. Formiranje prediktivnog stanja.
        3. Posmatranje stvarnog bita.
        4. Računanje greške.
        5. Ažuriranje pouzdanosti.
        6. Ažuriranje Berlekamp-Massey rekurzije.

    Budući rezultat ne učestvuje u sopstvenoj predikciji.

BINARNI SIGNALI

    39 pojedinačnih signala prisustva brojeva.
    31 zajednički signal parnosti.

    Ukupno 70 nezavisno učenih Berlekamp-Massey registara.

    Za oznaku broja j koristi se petobitna oznaka h(j).
    Oznake 33..39 dele petobitne oznake sa brojevima 1..7.

    Pojedinačne rekurzije zadržavaju identitet svih 39 brojeva.

    Za kombinaciju S:

        syndrome(S) = XOR svih h(j), j u S

    Za svaki nenulti petobitni vektor a:

        signal_a(S) = parity(a AND syndrome(S))

    Ovi signali opisuju zajedničke binarne odnose brojeva.

KVANTNI DEO

    Pet kubita.
    32 kompleksne amplitude.
    Lokalna Qiskit Statevector simulacija.

    Istorijska pouzdanost zajedničkih rekurzija određuje
    amplitudne koeficijente nenultih parnosti.

    Referentna amplituda određuje nultu komponentu.

    Qiskit izvršava Walsh-Hadamard transformaciju.

    Izlazna amplituda sindroma s:

        A(s) = sum_a m(a) * (-1)^parity(a AND s)
               / (sqrt(32) * norm(m))

    Bornovo pravilo:

        Q(s) = |A(s)|^2

    Interferencija neposredno određuje zajednički faktor
    prediktivne raspodele.

    Ovo nije QFT vremenskog signala.
    Transformacija se izvršava nad binarnom grupom GF(2)^5.

    Nema projekcije amplituda u 7 x 39.
    Nema matrice W.
    Nema Ridge sloja.
    Nema klasifikatora.
    Nema slučajnog merenja.

POUZDANOST REKURZIJA

    Za svaki registar uči se uslovna raspodela stvarnog bita
    kada je prethodno predviđena nula ili jedinica.

    Procena koristi ranije poznate rezultate.

    Jeffreysovi pseudobrojevi 0.5 stabilizuju početnu procenu
    i sprečavaju prerane zaključke na malom uzorku.

    Jačina stabilizacije bira se hronološkom validacijom.

    Rekurzija koja često greši može dobiti suprotan
    prediktivni smer ako istorijski podaci to podržavaju.

ZAJEDNIČKA RASPODELA

    Za pojedinačne kalibrisane verovatnoće p_j:

        odds_j = p_j / (1 - p_j)

    Za sedmočlanu kombinaciju S:

        R(S) = Q(syndrome(S)) * proizvod_j_u_S odds_j

        P(S) = R(S) / Z

    Z se računa tačno nad svim kombinacijama sa sedam brojeva.

    Nema prostog izbora sedam najvećih pojedinačnih vrednosti.

    Kvantni faktor zavisi od cele kombinacije.
    Dekoder istovremeno prati broj elemenata, XOR sindrom
    i dužinu završnog uzastopnog niza.

    Model može predložiti novi istorijski neviđeni skup.

OGRANIČENJA

    Petobitni sindrom ima 32 moguća stanja.
    Različite kombinacije mogu imati isti sindrom.

    Berlekamp-Massey pronalazi tačnu linearnu rekurziju prethodnog niza. 

    Kvantni faktor i pojedinačni faktori koriste povezane informacije. 
    Zajednička raspodela je normalizovana konstrukcija proizvoda faktora.

HRONOLOGIJA

    Prvih 70% prelaza: početno učenje.
    Sledećih 15%: validacija.
    Poslednjih 15%: odvojeni test.

    Registri i procene pouzdanosti adaptiraju se hronološki.
    Svaki rezultat postaje dostupan tek nakon predikcije.

    Hiperparametri se zaključavaju pre testa.
    Završno stanje uključuje sva poznata kola.
    Svih N - 1 istorijskih prelaza učestvuje u kalibraciji.

NEXT

    Tačno sedam različitih brojeva od 1 do 39.
    Najviše četiri uzastopna broja.
    Bez nasumičnog generisanja, dopunjavanja i zaokruživanja.

    Nema dodatnih filtera zbira, zona, parnosti,
    istorijskih ponavljanja ili rasporeda brojeva.

PROVERE

    Ugrađene provere izvršavaju se pri pokretanju fajla.

OKRUŽENJE

    Python 3.11
    NumPy
    Qiskit 1.4.4
    Apple M1
    16 GB RAM
"""

import hashlib
import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



DETAILS = False

NUMBER_COUNT = 39
PICK_COUNT = 7
MAX_CONSECUTIVE = 4

N_QUBITS = 5
STATE_COUNT = 2 ** N_QUBITS
PARITY_COUNT = STATE_COUNT - 1

SIGNAL_COUNT = NUMBER_COUNT + PARITY_COUNT

TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85
MIN_DRAWS = 100

# Jačina oslanjanja na dotadašnju osnovnu raspodelu.
CALIBRATION_GRID = (
    2.0,
    8.0,
    32.0,
    128.0,
)

# Jačina zajedničkih amplitudnih komponenti.
# Nijedan kandidat ne isključuje kvantni faktor.
INTERFERENCE_GRID = (
    0.25,
    0.50,
    1.00,
    2.00,
)

EVALUATION_BATCH_SIZE = 128

SIGNAL_IDS = np.arange(SIGNAL_COUNT, dtype=np.int64)
SYNDROMES = np.arange(STATE_COUNT, dtype=np.int64)

# Petobitne oznake 1..31, 0, 1..7.
NUMBER_LABELS = (
    np.arange(1, NUMBER_COUNT + 1, dtype=np.int64)
    % STATE_COUNT
)

PARITY_TABLE = np.asarray(
    [
        [
            (a & s).bit_count() & 1
            for s in range(STATE_COUNT)
        ]
        for a in range(STATE_COUNT)
    ],
    dtype=np.int8,
)

XOR_PERMUTATIONS = (
    NUMBER_LABELS[:, None]
    ^ SYNDROMES[None, :]
)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_draws(path):
    """
    CSV bez zaglavlja.

    Sedam različitih celih brojeva po redu.
    Hronologija se ne menja.
    """
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)
            fields = [item.strip('"') for item in fields]

            require(
                len(fields) == PICK_COUNT,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )

            require(
                all(
                    re.fullmatch(r"[+-]?\d+", item)
                    for item in fields
                ),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            numbers = tuple(
                int(item) for item in fields
            )

            require(
                all(
                    1 <= value <= NUMBER_COUNT
                    for value in numbers
                ),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )

            require(
                len(set(numbers)) == PICK_COUNT,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            # Sortira se samo unutar jednog kola.
            rows.append(sorted(numbers))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def longest_run(numbers):
    if len(numbers) == 0:
        return 0

    current = 1
    longest = 1

    for left, right in zip(numbers[:-1], numbers[1:]):
        current = current + 1 if right == left + 1 else 1
        longest = max(longest, current)

    return longest


def encode_signals(draws):
    """
    Formira 39 pojedinačnih i 31 zajednički binarni signal.
    """
    n = len(draws)

    individual = np.zeros(
        (n, NUMBER_COUNT),
        dtype=np.int8,
    )

    np.put_along_axis(
        individual,
        draws - 1,
        1,
        axis=1,
    )

    labels = NUMBER_LABELS[draws - 1]

    syndromes = np.bitwise_xor.reduce(
        labels,
        axis=1,
    ).astype(np.int64)

    joint = PARITY_TABLE[1:, syndromes].T

    signals = np.concatenate(
        (individual, joint),
        axis=1,
    )

    require(
        signals.shape == (n, SIGNAL_COUNT),
        "Neispravan broj binarnih signala.",
    )

    require(
        np.all(individual.sum(axis=1) == PICK_COUNT),
        "Kodiranje nije sačuvalo sedam brojeva.",
    )

    return signals, syndromes


class BerlekampMassey:
    """
    Inkrementalni Berlekamp-Massey nad GF(2).

    C i B su polinomi predstavljeni Python celim brojevima.

    Bit i polinoma C predstavlja koeficijent uz x^i.

    history:
        bit 0 = poslednji poznati bit;
        bit 1 = pretposlednji bit;
        itd.

    Python bit_count omogućava tačno računanje parnosti
    dugih registara bez Python petlje kroz sve koeficijente.
    """

    __slots__ = (
        "C",
        "B",
        "L",
        "shift",
        "history",
        "length",
    )

    def __init__(self):
        self.C = 1
        self.B = 1

        self.L = 0
        self.shift = 1

        self.history = 0
        self.length = 0

    def predict(self):
        """
        Sledeći bit prema trenutno naučenoj rekurziji.
        """
        feedback = self.C >> 1

        return (
            feedback & self.history
        ).bit_count() & 1

    def observe(self, bit):
        """
        Ažurira najkraću rekurziju nakon poznatog rezultata.
        """
        bit = int(bit)

        require(
            bit in (0, 1),
            "Berlekamp-Massey zahteva binarni ulaz.",
        )

        discrepancy = bit ^ self.predict()

        if discrepancy:
            previous_C = self.C

            self.C ^= self.B << self.shift

            if 2 * self.L <= self.length:
                self.L = self.length + 1 - self.L
                self.B = previous_C
                self.shift = 1
            else:
                self.shift += 1
        else:
            self.shift += 1

        self.history = (self.history << 1) | bit
        self.length += 1

        require(
            self.C & 1,
            "Polinom rekurzije nema konstantni član jedan.",
        )

        require(
            self.C.bit_length() - 1 <= self.L,
            "Stepen polinoma prelazi dužinu registra.",
        )

        return discrepancy


@dataclass
class PredictionRecord:
    """
    Dovoljna statistika dostupna pre sledećeg kola.
    """

    baseline: np.ndarray
    successes: np.ndarray
    observations: np.ndarray
    predicted_bits: np.ndarray


class RecurrenceBank:
    """
    Banka od 70 inkrementalnih registara.

    Za svaki predviđeni bit uči se uslovna verovatnoća
    da će stvarni bit biti jedan.
    """

    def __init__(self, first_signals):
        self.registers = [
            BerlekampMassey()
            for _ in range(SIGNAL_COUNT)
        ]

        self.ones = np.asarray(
            first_signals,
            dtype=np.float64,
        ).copy()

        self.observations = np.zeros(
            (SIGNAL_COUNT, 2),
            dtype=np.float64,
        )

        self.successes = np.zeros(
            (SIGNAL_COUNT, 2),
            dtype=np.float64,
        )

        self.draw_count = 1
        self.transitions = 0

        for register, bit in zip(
            self.registers,
            first_signals,
        ):
            register.observe(int(bit))

    def predict_record(self):
        predicted = np.fromiter(
            (
                register.predict()
                for register in self.registers
            ),
            dtype=np.int64,
            count=SIGNAL_COUNT,
        )

        # Procena samo iz prethodno poznatih kola.
        baseline = (
            self.ones + 0.5
        ) / (
            self.draw_count + 1.0
        )

        successes = self.successes[
            SIGNAL_IDS,
            predicted,
        ].copy()

        observations = self.observations[
            SIGNAL_IDS,
            predicted,
        ].copy()

        return PredictionRecord(
            baseline=baseline,
            successes=successes,
            observations=observations,
            predicted_bits=predicted,
        )

    def observe(self, record, actual):
        actual = np.asarray(
            actual,
            dtype=np.int64,
        )

        self.observations[
            SIGNAL_IDS,
            record.predicted_bits,
        ] += 1.0

        self.successes[
            SIGNAL_IDS,
            record.predicted_bits,
        ] += actual

        self.ones += actual

        for register, bit in zip(
            self.registers,
            actual,
        ):
            register.observe(int(bit))

        self.draw_count += 1
        self.transitions += 1

    def complexities(self):
        return np.asarray(
            [
                register.L
                for register in self.registers
            ],
            dtype=np.int64,
        )


@dataclass
class HistoryRecords:
    baseline: np.ndarray
    successes: np.ndarray
    observations: np.ndarray

    def calibrated(self, strength):
        """
        Uslovna regresija raspodele binarnog ishoda.

        Kalibracija ne koristi buduće rezultate.
        """
        require(
            strength > 0.0,
            "Jačina kalibracije mora biti pozitivna.",
        )

        probability = (
            self.successes
            + strength * self.baseline
        ) / (
            self.observations + strength
        )

        require(
            np.isfinite(probability).all()
            and np.all(probability > 0.0)
            and np.all(probability < 1.0),
            "Kalibrisane verovatnoće su van otvorenog opsega.",
        )

        return probability


def chronological_block(bank, signals, start, stop, save):
    """
    Obrađuje prelaze start..stop-1.

    Za prelaz t:
        poznata su kola 0..t;
        cilj je kolo t+1.
    """
    require(
        bank.transitions == start,
        "Neispravan početak hronološkog bloka.",
    )

    count = stop - start

    if save:
        baseline = np.empty(
            (count, SIGNAL_COUNT),
            dtype=np.float64,
        )

        successes = np.empty_like(baseline)
        observations = np.empty_like(baseline)

    for transition in range(start, stop):
        record = bank.predict_record()

        if save:
            position = transition - start

            baseline[position] = record.baseline
            successes[position] = record.successes
            observations[position] = record.observations

        # Stvarno kolo postaje dostupno tek posle predikcije.
        actual = signals[transition + 1]

        bank.observe(record, actual)

    require(
        bank.transitions == stop,
        "Nisu obrađeni svi zahtevani prelazi.",
    )

    if not save:
        return None

    return HistoryRecords(
        baseline=baseline,
        successes=successes,
        observations=observations,
    )


def single_record(record):
    return HistoryRecords(
        baseline=record.baseline[None, :],
        successes=record.successes[None, :],
        observations=record.observations[None, :],
    )


class QuantumParityInterference:
    """
    Kvantna Walsh-Hadamard transformacija nad GF(2)^5.

    Ulaz je amplitudna reprezentacija kalibrisanih
    zajedničkih binarnih rekurzija.

    Nulta amplituda je referenca.
    Ostale amplitude nose potpisane momente parnosti.

    Qiskit generiše operator koji neposredno određuje
    zajedničku prediktivnu raspodelu.
    """

    def __init__(self):
        circuit = QuantumCircuit(N_QUBITS)

        for qubit in range(N_QUBITS):
            circuit.h(qubit)

        self.circuit = circuit

        self.operator = np.asarray(
            Operator(circuit).data,
            dtype=np.complex128,
        )

        require(
            np.allclose(
                self.operator.conj().T @ self.operator,
                np.eye(STATE_COUNT),
                atol=1e-11,
                rtol=0.0,
            ),
            "Qiskit Hadamardov operator nije unitaran.",
        )

    @staticmethod
    def prepare(parity_probability, gain):
        parity_probability = np.atleast_2d(
            np.asarray(
                parity_probability,
                dtype=np.float64,
            )
        )

        require(
            parity_probability.shape[1] == PARITY_COUNT,
            "Neispravan broj zajedničkih parnosti.",
        )

        require(
            gain > 0.0,
            "Jačina interferencije mora biti pozitivna.",
        )

        require(
            np.isfinite(parity_probability).all()
            and np.all(parity_probability >= 0.0)
            and np.all(parity_probability <= 1.0),
            "Neispravne verovatnoće parnosti.",
        )

        # E[(-1)^bit] = P(0) - P(1).
        moments = 1.0 - 2.0 * parity_probability

        amplitudes = np.empty(
            (
                len(parity_probability),
                STATE_COUNT,
            ),
            dtype=np.complex128,
        )

        amplitudes[:, 0] = 1.0
        amplitudes[:, 1:] = gain * moments

        norms = np.linalg.norm(
            amplitudes,
            axis=1,
            keepdims=True,
        )

        amplitudes /= norms

        require(
            np.allclose(
                np.sum(np.abs(amplitudes) ** 2, axis=1),
                1.0,
                atol=1e-11,
            ),
            "Početno kvantno stanje nije normalizovano.",
        )

        return amplitudes

    @staticmethod
    def born(output):
        probability = np.abs(output) ** 2

        require(
            np.isfinite(probability).all()
            and np.all(probability >= 0.0),
            "Qiskit izlaz ima neispravne mase.",
        )

        mass = probability.sum(
            axis=-1,
            keepdims=True,
        )

        require(
            np.allclose(
                mass,
                1.0,
                atol=1e-10,
                rtol=0.0,
            ),
            "Kvantna evolucija nije sačuvala normu.",
        )

        # Korekcija isključivo numeričke greške zaokruživanja.
        return probability / mass

    def batch(self, parity_probability, gain):
        """
        Tačna grupna primena matrice Qiskit kola.
        Koristi se za validaciju i test.
        """
        amplitudes = self.prepare(
            parity_probability,
            gain,
        )

        output = amplitudes @ self.operator.T

        return self.born(output)

    def direct(self, parity_probability, gain):
        """
        Direktna Statevector simulacija u završnoj NEXT predikciji.
        """
        amplitudes = self.prepare(
            parity_probability,
            gain,
        )[0]

        state = Statevector(amplitudes).evolve(
            self.circuit
        )

        return self.born(state.data)


def individual_log_odds(probability):
    probability = np.asarray(
        probability,
        dtype=np.float64,
    )

    require(
        np.isfinite(probability).all()
        and np.all(probability > 0.0)
        and np.all(probability < 1.0),
        "Neispravna pojedinačna raspodela.",
    )

    log_odds = (
        np.log(probability)
        - np.log1p(-probability)
    )

    # Za kombinacije fiksne veličine k oduzimanje iste
    # konstante od svih log odnosa ne menja raspodelu.
    return log_odds - np.max(
        log_odds,
        axis=-1,
        keepdims=True,
    )


def syndrome_partition(
    log_odds,
    labels=NUMBER_LABELS,
    pick_count=PICK_COUNT,
):
    """
    Tačno sabiranje mase po broju elemenata i XOR sindromu.

    D[k, s] sadrži zbir proizvoda odnosa svih do sada
    obrađenih k-elementnih skupova sa sindromom s.

    Prolazak po k unazad garantuje da isti broj ne može
    biti izabran više puta.
    """
    log_odds = np.atleast_2d(
        np.asarray(log_odds, dtype=np.float64)
    )

    labels = np.asarray(labels, dtype=np.int64)

    batch, n = log_odds.shape

    require(
        len(labels) == n
        and 0 <= pick_count <= n,
        "Neispravne dimenzije normalizacije.",
    )

    require(
        np.all((labels >= 0) & (labels < STATE_COUNT)),
        "Oznake izlaze iz petobitnog prostora.",
    )

    require(
        np.isfinite(log_odds).all(),
        "Logaritamski odnosi nisu konačni.",
    )

    weights = np.exp(log_odds)

    dp = np.zeros(
        (
            batch,
            pick_count + 1,
            STATE_COUNT,
        ),
        dtype=np.float64,
    )

    dp[:, 0, 0] = 1.0

    for position, label in enumerate(labels):
        permutation = SYNDROMES ^ int(label)

        upper = min(
            pick_count,
            position + 1,
        )

        for count in range(upper, 0, -1):
            previous = np.take(
                dp[:, count - 1, :],
                permutation,
                axis=1,
            )

            dp[:, count, :] += (
                weights[:, position, None]
                * previous
            )

    result = dp[:, pick_count, :]

    require(
        np.isfinite(result).all()
        and np.all(result >= 0.0),
        "Neispravna masa XOR sindroma.",
    )

    require(
        np.all(result.sum(axis=1) > 0.0),
        "Normalizacija nema pozitivnu masu.",
    )

    return result


def normalization_by_syndrome(
    syndrome_mass,
    quantum_probability,
):
    require(
        syndrome_mass.shape == quantum_probability.shape,
        "Neusklađene raspodele sindroma.",
    )

    normalization = np.sum(
        syndrome_mass * quantum_probability,
        axis=1,
    )

    require(
        np.isfinite(normalization).all()
        and np.all(normalization > 0.0),
        "Zajednička normalizacija nije pozitivna.",
    )

    return normalization


@dataclass
class Metrics:
    count: int
    nll: float
    zero_mass: int


def evaluate_grid(
    records,
    draws,
    syndromes,
    quantum,
    calibration_grid,
    interference_grid,
):
    """
    Hronološki sačuvane prognoze nastale su pre svojih ciljeva.

    Ista istorijska prediktivna stanja mogu se oceniti
    za više hiperparametara bez menjanja rekurzija.

    NLL se računa za celu stvarnu kombinaciju.
    """
    count = len(draws)

    require(
        count == len(records.baseline)
        and count == len(syndromes)
        and count > 0,
        "Neispravan evaluacioni skup.",
    )

    results = {}

    for strength in calibration_grid:
        calibrated = records.calibrated(strength)

        individual = calibrated[:, :NUMBER_COUNT]
        parity_probability = calibrated[:, NUMBER_COUNT:]

        all_log_odds = individual_log_odds(individual)

        totals = {
            gain: 0.0
            for gain in interference_grid
        }

        zero_counts = {
            gain: 0
            for gain in interference_grid
        }

        for start in range(0, count, EVALUATION_BATCH_SIZE):
            stop = min(
                start + EVALUATION_BATCH_SIZE,
                count,
            )

            block_odds = all_log_odds[start:stop]

            syndrome_mass = syndrome_partition(
                block_odds
            )

            actual = draws[start:stop] - 1

            selected_log_odds = np.take_along_axis(
                block_odds,
                actual,
                axis=1,
            ).sum(axis=1)

            actual_syndromes = syndromes[start:stop]
            rows = np.arange(stop - start)

            for gain in interference_grid:
                quantum_probability = quantum.batch(
                    parity_probability[start:stop],
                    gain,
                )

                normalization = normalization_by_syndrome(
                    syndrome_mass,
                    quantum_probability,
                )

                selected_quantum = quantum_probability[
                    rows,
                    actual_syndromes,
                ]

                zero_counts[gain] += int(
                    np.count_nonzero(
                        selected_quantum == 0.0
                    )
                )

                with np.errstate(divide="ignore"):
                    losses = (
                        np.log(normalization)
                        - selected_log_odds
                        - np.log(selected_quantum)
                    )

                require(
                    not np.isnan(losses).any()
                    and np.min(losses) >= -1e-8,
                    "Neispravna NLL cele kombinacije.",
                )

                totals[gain] += float(
                    np.sum(losses)
                )

        for gain in interference_grid:
            results[(strength, gain)] = Metrics(
                count=count,
                nll=totals[gain] / count,
                zero_mass=zero_counts[gain],
            )

    return results


def print_metrics(label, metrics):
    print(
        f"{label}: NLL {metrics.nll:.6f}"
        f" | kola {metrics.count}"
    )

    if metrics.zero_mass:
        print(
            f"{label}: nulta masa "
            f"{metrics.zero_mass} puta."
        )


@dataclass
class MapResult:
    numbers: np.ndarray
    syndrome: int
    log_probability: float
    normalization: float


def decode_maximum(
    log_odds,
    quantum_probability,
    labels=NUMBER_LABELS,
    pick_count=PICK_COUNT,
    max_run=MAX_CONSECUTIVE,
):
    """
    Tačan globalni maksimum zajedničke raspodele.

    Dinamičko stanje:

        broj izabranih elemenata;
        XOR sindrom;
        dužina završnog uzastopnog niza.

    Za isto stanje dovoljna je putanja sa najvećom masom.

    Kvantna masa sindroma dodaje se tek nakon što je
    pronađen njegov najbolji dozvoljeni predstavnik.
    """
    log_odds = np.asarray(
        log_odds,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    quantum_probability = np.asarray(
        quantum_probability,
        dtype=np.float64,
    )

    n = len(labels)

    require(
        log_odds.shape == (n,)
        and quantum_probability.shape == (STATE_COUNT,),
        "Neispravne dimenzije dekodera.",
    )

    require(
        0 <= pick_count <= n
        and max_run >= 1,
        "Neispravna ograničenja dekodera.",
    )

    require(
        np.all(quantum_probability >= 0.0)
        and np.isclose(
            quantum_probability.sum(),
            1.0,
            atol=1e-10,
        ),
        "Neispravna kvantna raspodela dekodera.",
    )

    dp = {
        (0, 0, 0): (0.0, ())
    }

    for position in range(n):
        number = position + 1
        label = int(labels[position])
        remaining = n - position - 1

        updated = {}

        for (count, syndrome, run), (score, path) in dp.items():

            # Mogućnost da broj nije izabran.
            if count + remaining >= pick_count:
                key = (
                    count,
                    syndrome,
                    0,
                )

                current = updated.get(key)

                if current is None or score > current[0]:
                    updated[key] = (
                        score,
                        path,
                    )

            # Mogućnost da broj jeste izabran.
            if count < pick_count and run < max_run:
                following_count = count + 1

                if following_count + remaining < pick_count:
                    continue

                following_syndrome = syndrome ^ label
                following_run = run + 1

                following_score = (
                    score + float(log_odds[position])
                )

                key = (
                    following_count,
                    following_syndrome,
                    following_run,
                )

                current = updated.get(key)

                if (
                    current is None
                    or following_score > current[0]
                ):
                    updated[key] = (
                        following_score,
                        path + (number,),
                    )

        require(
            len(updated) > 0,
            "Nema dozvoljene putanje kroz XOR dekoder.",
        )

        dp = updated

    best_score = -np.inf
    best_path = None
    best_syndrome = None

    for (count, syndrome, _), (score, path) in dp.items():
        if count != pick_count:
            continue

        quantum_mass = float(
            quantum_probability[syndrome]
        )

        if quantum_mass <= 0.0:
            continue

        total_score = (
            score + math.log(quantum_mass)
        )

        if total_score > best_score:
            best_score = total_score
            best_path = path
            best_syndrome = syndrome

    require(
        best_path is not None,
        "Nema dozvoljene kombinacije sa pozitivnom kvantnom masom.",
    )

    numbers = np.asarray(
        best_path,
        dtype=np.int64,
    )

    require(
        len(numbers) == pick_count
        and len(np.unique(numbers)) == pick_count,
        "Dekoder nije izabrao traženi broj različitih elemenata.",
    )

    require(
        longest_run(numbers) <= max_run,
        "Dekoder je prekršio ograničenje uzastopnih brojeva.",
    )

    reconstructed_syndrome = 0

    for number in numbers:
        reconstructed_syndrome ^= int(
            labels[number - 1]
        )

    require(
        reconstructed_syndrome == best_syndrome,
        "XOR sindrom izabrane kombinacije nije ispravan.",
    )

    reconstructed_score = (
        float(np.sum(log_odds[numbers - 1]))
        + math.log(
            float(quantum_probability[best_syndrome])
        )
    )

    require(
        np.isclose(
            reconstructed_score,
            best_score,
            atol=1e-10,
            rtol=0.0,
        ),
        "Masa rekonstruisane kombinacije nije dosledna.",
    )

    syndrome_mass = syndrome_partition(
        log_odds,
        labels,
        pick_count,
    )

    normalization = float(
        normalization_by_syndrome(
            syndrome_mass,
            quantum_probability[None, :],
        )[0]
    )

    log_probability = (
        best_score - math.log(normalization)
    )

    require(
        log_probability <= 1e-8,
        "Verovatnoća NEXT kombinacije prelazi jedan.",
    )

    return MapResult(
        numbers=numbers,
        syndrome=int(best_syndrome),
        log_probability=log_probability,
        normalization=normalization,
    )


def brute_linear_complexity(sequence):
    """
    Nezavisna potpuna provera za kratke binarne nizove.
    Ne koristi se za predikciju.
    """
    sequence = tuple(int(value) for value in sequence)
    n = len(sequence)

    for length in range(n + 1):
        for coefficients in range(1 << length):
            valid = True

            for position in range(length, n):
                predicted = 0

                for lag in range(1, length + 1):
                    if coefficients & (1 << (lag - 1)):
                        predicted ^= sequence[position - lag]

                if predicted != sequence[position]:
                    valid = False
                    break

            if valid:
                return length

    raise ValueError(
        "Potpuna provera nije našla linearnu rekurziju."
    )


def internal_checks():
    """
    Determinističke provere.
    Bez slučajnih uzoraka i bez pristupa CSV rezultatima.
    """

    # Sve binarne sekvence dužine od jedan do sedam.
    for length in range(1, 8):
        for value in range(1 << length):
            sequence = [
                (value >> position) & 1
                for position in range(length)
            ]

            register = BerlekampMassey()

            for bit in sequence:
                register.observe(bit)

            exact = brute_linear_complexity(sequence)

            require(
                register.L == exact,
                "Berlekamp–Massey nije našao minimalnu rekurziju.",
            )

    # Poznati registar x^3 + x + 1.
    sequence = [1, 0, 0]

    for _ in range(40):
        sequence.append(
            sequence[-1] ^ sequence[-3]
        )

    register = BerlekampMassey()

    for bit in sequence[:20]:
        register.observe(bit)

    require(
        register.L == 3,
        "Poznata rekurzija nema očekivanu složenost tri.",
    )

    for actual in sequence[20:]:
        require(
            register.predict() == actual,
            "Rekurzija ne reprodukuje poznati nastavak.",
        )
        register.observe(actual)

    # Granični slučajevi konstantnih nizova.
    zeros = BerlekampMassey()
    ones = BerlekampMassey()

    for _ in range(16):
        zeros.observe(0)
        ones.observe(1)

    require(
        zeros.L == 0 and zeros.predict() == 0,
        "Neispravna rekurzija nultog niza.",
    )

    require(
        ones.L == 1 and ones.predict() == 1,
        "Neispravna rekurzija konstantnog niza jedinica.",
    )

    quantum = QuantumParityInterference()

    # Nezavisna provera Walsh–Hadamardove matrice.
    analytical = (
        1.0 - 2.0 * PARITY_TABLE.astype(np.float64)
    ) / math.sqrt(STATE_COUNT)

    require(
        np.allclose(
            quantum.operator,
            analytical,
            atol=1e-11,
        ),
        "Qiskit operator se razlikuje od Walsh–Hadamardove matrice.",
    )

    # Potpuno poznate parnosti moraju identifikovati pravi sindrom.
    for syndrome in range(STATE_COUNT):
        parity_probability = PARITY_TABLE[
            1:,
            syndrome,
        ].astype(np.float64)

        probability = quantum.direct(
            parity_probability,
            1.0,
        )

        require(
            np.argmax(probability) == syndrome
            and np.isclose(
                probability[syndrome],
                1.0,
                atol=1e-10,
            ),
            "Qiskit nije rekonstruisao poznati XOR sindrom.",
        )

    # Neinformativne parnosti daju ravnomernu masu sindroma.
    # Ovo je granični matematički slučaj, ne izlazna pretpostavka.
    neutral = np.full(
        PARITY_COUNT,
        0.5,
        dtype=np.float64,
    )

    neutral_probability = quantum.direct(
        neutral,
        1.0,
    )

    require(
        np.allclose(
            neutral_probability,
            1.0 / STATE_COUNT,
            atol=1e-11,
        ),
        "Neispravan neutralni slučaj kvantne interferencije.",
    )

    # Direktna Qiskit simulacija naspram grupnog računa.
    positions = np.arange(
        PARITY_COUNT,
        dtype=np.float64,
    )

    test_parity = (
        0.50 + 0.18 * np.sin(positions * 0.31 + 0.2)
    )

    direct_probability = quantum.direct(
        test_parity,
        0.75,
    )

    batch_probability = quantum.batch(
        test_parity[None, :],
        0.75,
    )[0]

    require(
        np.allclose(
            direct_probability,
            batch_probability,
            atol=1e-11,
        ),
        "Grupni račun se razlikuje od Statevector simulacije.",
    )

    # Potpuna enumeracija malog prostora kombinacija.
    small_n = 10
    small_k = 4
    small_max_run = 2

    labels = np.asarray(
        [1, 3, 5, 7, 9, 11, 13, 15, 17, 19],
        dtype=np.int64,
    )

    small_probability = np.asarray(
        [
            0.12,
            0.23,
            0.35,
            0.19,
            0.44,
            0.16,
            0.28,
            0.33,
            0.21,
            0.37,
        ],
        dtype=np.float64,
    )

    small_log_odds = individual_log_odds(
        small_probability
    )

    brute_mass = np.zeros(
        STATE_COUNT,
        dtype=np.float64,
    )

    best_allowed_mass = -np.inf
    mass_terms = []

    for row in combinations(range(1, small_n + 1), small_k):
        syndrome = 0
        score = 0.0

        for number in row:
            syndrome ^= int(labels[number - 1])
            score += float(
                small_log_odds[number - 1]
            )

        local_mass = math.exp(score)
        brute_mass[syndrome] += local_mass

        joint_mass = (
            local_mass * direct_probability[syndrome]
        )

        mass_terms.append(float(joint_mass))

        if longest_run(row) <= small_max_run:
            best_allowed_mass = max(
                best_allowed_mass,
                float(joint_mass),
            )

    calculated_mass = syndrome_partition(
        small_log_odds,
        labels,
        small_k,
    )[0]

    require(
        np.allclose(
            brute_mass,
            calculated_mass,
            atol=1e-11,
        ),
        "XOR normalizacija se razlikuje od potpune enumeracije.",
    )

    brute_normalization = math.fsum(mass_terms)

    result = decode_maximum(
        small_log_odds,
        direct_probability,
        labels,
        small_k,
        small_max_run,
    )

    require(
        np.isclose(
            result.normalization,
            brute_normalization,
            atol=1e-11,
        ),
        "Normalizaciona konstanta cele raspodele nije ispravna.",
    )

    require(
        np.isclose(
            math.exp(result.log_probability),
            best_allowed_mass / brute_normalization,
            atol=1e-11,
        ),
        "XOR dekoder nije izabrao globalni dozvoljeni maksimum.",
    )

    # Granični slučaj praznog skupa.
    empty = syndrome_partition(
        small_log_odds,
        labels,
        0,
    )[0]

    require(
        np.isclose(empty[0], 1.0)
        and np.isclose(empty[1:].sum(), 0.0),
        "Neispravan granični slučaj praznog skupa.",
    )

    # Provera da buduća kola ne menjaju ranije prognoze.
    test_draws = np.asarray(
        [
            [1, 6, 11, 16, 21, 26, 39],
            [2, 7, 12, 17, 22, 27, 38],
            [3, 8, 13, 18, 23, 28, 37],
            [4, 9, 14, 19, 24, 29, 36],
            [5, 10, 15, 20, 25, 30, 35],
            [1, 8, 14, 17, 26, 31, 39],
        ],
        dtype=np.int64,
    )

    signals, _ = encode_signals(test_draws)

    full_bank = RecurrenceBank(signals[0])
    prefix_bank = RecurrenceBank(signals[0])

    full_records = chronological_block(
        full_bank,
        signals,
        0,
        5,
        True,
    )

    prefix_records = chronological_block(
        prefix_bank,
        signals[:4],
        0,
        3,
        True,
    )

    require(
        np.allclose(
            full_records.calibrated(8.0)[:3],
            prefix_records.calibrated(8.0),
            atol=1e-12,
        ),
        "Budući podaci menjaju ranije predikcije.",
    )

    require(
        longest_run([3, 4, 5, 6, 12, 19, 32]) == 4
        and longest_run([3, 4, 5, 6, 7, 19, 32]) == 5,
        "Provera uzastopnih brojeva nije ispravna.",
    )


def run_file(path, quantum):
    draws = read_draws(path)
    signals, syndromes = encode_signals(draws)

    transition_count = len(draws) - 1

    train_end = int(
        TRAIN_FRACTION * transition_count
    )

    valid_end = int(
        VALID_END_FRACTION * transition_count
    )

    require(
        1 < train_end < valid_end < transition_count,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    bank = RecurrenceBank(signals[0])

    # 1. Početno hronološko učenje.
    chronological_block(
        bank,
        signals,
        0,
        train_end,
        False,
    )

    # 2. Validacija.
    # Svaka prognoza nastaje pre stvarnog rezultata.
    validation_records = chronological_block(
        bank,
        signals,
        train_end,
        valid_end,
        True,
    )

    validation_results = evaluate_grid(
        validation_records,
        draws[train_end + 1:valid_end + 1],
        syndromes[train_end + 1:valid_end + 1],
        quantum,
        CALIBRATION_GRID,
        INTERFERENCE_GRID,
    )

    candidates = [
        (
            metrics.nll,
            float(strength),
            float(gain),
            metrics,
        )
        for (strength, gain), metrics in validation_results.items()
        if math.isfinite(metrics.nll)
    ]

    require(
        len(candidates) > 0,
        "Nijedan kandidat nije dao konačnu validacionu grešku.",
    )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        )
    )

    (
        _,
        best_strength,
        best_gain,
        validation_metrics,
    ) = candidates[0]

    del validation_records

    # 3. Odvojeni test.
    # Hiperparametri su zaključani pre početka testa.
    test_records = chronological_block(
        bank,
        signals,
        valid_end,
        transition_count,
        True,
    )

    test_results = evaluate_grid(
        test_records,
        draws[valid_end + 1:],
        syndromes[valid_end + 1:],
        quantum,
        (best_strength,),
        (best_gain,),
    )

    test_metrics = test_results[
        (best_strength, best_gain)
    ]

    del test_records

    # 4. Završni model.
    # Banka je hronološki obradila celu istoriju.
    require(
        bank.transitions == transition_count
        and bank.draw_count == len(draws),
        "Završno učenje nije obuhvatilo celu istoriju.",
    )

    require(
        all(
            register.length == len(draws)
            for register in bank.registers
        ),
        "Najmanje jedna rekurzija nije obradila sva kola.",
    )

    require(
        np.all(
            bank.observations.sum(axis=1)
            == transition_count
        ),
        "Kalibracija nije obuhvatila sve istorijske prelaze.",
    )

    next_record = bank.predict_record()

    calibrated = single_record(
        next_record
    ).calibrated(
        best_strength
    )[0]

    individual_probability = calibrated[
        :NUMBER_COUNT
    ]

    parity_probability = calibrated[
        NUMBER_COUNT:
    ]

    next_log_odds = individual_log_odds(
        individual_probability
    )

    # Direktna Qiskit simulacija učestvuje u NEXT predikciji.
    next_quantum_probability = quantum.direct(
        parity_probability,
        best_gain,
    )

    # Provera istog operatora u grupnom računu.
    batch_probability = quantum.batch(
        parity_probability[None, :],
        best_gain,
    )[0]

    require(
        np.allclose(
            next_quantum_probability,
            batch_probability,
            atol=1e-11,
            rtol=0.0,
        ),
        "Direktna NEXT simulacija se razlikuje od grupnog računa.",
    )

    # 5. Tačan dozvoljeni maksimum cele raspodele.
    result = decode_maximum(
        next_log_odds,
        next_quantum_probability,
    )

    next_numbers = result.numbers

    require(
        len(next_numbers) == PICK_COUNT
        and len(np.unique(next_numbers)) == PICK_COUNT,
        "NEXT ne sadrži sedam različitih brojeva.",
    )

    require(
        np.all(
            (next_numbers >= 1)
            & (next_numbers <= NUMBER_COUNT)
        ),
        "NEXT sadrži broj van opsega 1–39.",
    )

    require(
        longest_run(next_numbers) <= MAX_CONSECUTIVE,
        "NEXT ima više od četiri uzastopna broja.",
    )

    # Provera neograničenog maksimuma.
    unrestricted = decode_maximum(
        next_log_odds,
        next_quantum_probability,
        max_run=PICK_COUNT,
    )

    require(
        result.log_probability
        <= unrestricted.log_probability + 1e-9,
        "Dozvoljeni maksimum prelazi neograničeni maksimum.",
    )

    # Dijagnostika istorijskih ponavljanja.
    repeated = bool(
        np.any(
            np.all(
                draws == next_numbers[None, :],
                axis=1,
            )
        )
    )

    print_metrics("Validacija", validation_metrics)
    print_metrics("Test", test_metrics)

    print(
        "NEXT:",
        " ".join(
            f"{int(number):02d}"
            for number in next_numbers
        ),
    )

    # Ako je kvantni faktor praktično konstantan,
    # prijavljuje se moguća degeneracija.
    if float(np.ptp(next_quantum_probability)) < 1e-12:
        print(
            "Provera modela: kvantni faktor ne razlikuje sindrome."
        )

    if DETAILS:
        complexities = bank.complexities()

        print(
            f"Kola: {len(draws)}"
            f" | Završnih prelaza: {transition_count}"
        )

        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transition_count - valid_end}"
        )

        print(
            f"Kalibracija: {best_strength:g}"
            f" | Interferencija: {best_gain:g}"
        )

        print(
            "Prosečna složenost pojedinačnih registara:",
            f"{np.mean(complexities[:NUMBER_COUNT]):.2f}",
        )

        print(
            "Prosečna složenost zajedničkih registara:",
            f"{np.mean(complexities[NUMBER_COUNT:]):.2f}",
        )

        print(
            f"NEXT XOR sindrom: {result.syndrome}"
        )

        print(
            f"Kvantna masa sindroma: "
            f"{next_quantum_probability[result.syndrome]:.10f}"
        )

        print(
            f"Normalizaciona konstanta: "
            f"{result.normalization:.12g}"
        )

        print(
            f"Masa NEXT unutar modela: "
            f"{math.exp(result.log_probability):.12g}"
        )

        print(
            "NEXT postoji u istoriji:",
            "DA" if repeated else "NE",
        )

        if longest_run(unrestricted.numbers) > MAX_CONSECUTIVE:
            print(
                "Neograničeni maksimum ima predug uzastopni niz."
            )
            print(
                "NEXT je dozvoljeni maksimum iste raspodele."
            )

        if next_numbers[-1] - next_numbers[0] <= 10:
            print(
                "Dijagnostika: izrazito grupisana NEXT kombinacija."
            )

        syndrome_mass = syndrome_partition(
            next_log_odds
        )[0]

        normalized_syndromes = (
            syndrome_mass
            * next_quantum_probability
            / result.normalization
        )

        require(
            np.isclose(
                normalized_syndromes.sum(),
                1.0,
                atol=1e-10,
            ),
            "Završna raspodela sindroma nije normalizovana.",
        )

        print(
            f"Suma uslovne raspodele: "
            f"{normalized_syndromes.sum():.12f}"
        )

    return {
        "file": path.name,
        "next": tuple(
            int(number)
            for number in next_numbers
        ),
        "history_hash": hashlib.sha256(
            draws.tobytes()
        ).hexdigest(),
        "individual": individual_probability.copy(),
        "quantum": next_quantum_probability.copy(),
        "complexities": bank.complexities(),
    }


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(
            result["next"],
            [],
        ).append(result)

    for group in groups.values():
        if len(group) < 2:
            continue

        print()
        print(
            "Provera istog NEXT:",
            " | ".join(
                item["file"]
                for item in group
            ),
        )

        histories = {
            item["history_hash"]
            for item in group
        }

        if len(histories) == 1:
            print("Učitane istorije su identične.")
        else:
            print("Istorije se razlikuju.")

        reference = group[0]

        same_individual = all(
            np.allclose(
                reference["individual"],
                item["individual"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        same_quantum = all(
            np.allclose(
                reference["quantum"],
                item["quantum"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        same_complexity = all(
            np.array_equal(
                reference["complexities"],
                item["complexities"],
            )
            for item in group[1:]
        )

        if same_individual and same_quantum:
            print(
                "Završni prediktivni faktori su jednaki."
                " Potreban je detaljniji pregled."
            )
        else:
            print(
                "Prediktivni faktori se razlikuju."
                " Isti maksimum ostaje nepromenjen."
            )

        if DETAILS:
            print(
                "Jednake složenosti registara:",
                "DA" if same_complexity else "NE",
            )

            print(
                "Jednake kvantne raspodele:",
                "DA" if same_quantum else "NE",
            )


def main():
    print("Quantum Berlekamp-Massey V1")
    print("70 GF(2) rekurzija | Qiskit interferencija | XOR dekoder")
    print("NLL cele kombinacije: niže je bolje.")

    internal_checks()

    if DETAILS:
        print("Ugrađene matematičke i kvantne provere: prošle.")

    quantum = QuantumParityInterference()

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(
                run_file(path, quantum)
            )

        except Exception as error:
            failures.append(path.name)

            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
Quantum Berlekamp-Massey V1
70 GF(2) rekurzija | Qiskit interferencija | XOR dekoder
NLL cele kombinacije: niže je bolje.

loto7_4736_k99.csv
Validacija: NLL 16.551464 | kola 710
Test: NLL 16.546671 | kola 711
NEXT: 08 09 18 23 26 32 37

loto7_4736_k99_loto_2990.csv
Validacija: NLL 16.574850 | kola 448
Test: NLL 16.546663 | kola 449
NEXT: 08 16 21 22 23 34 37

loto7_4736_k99_loto_plus_1746.csv
Validacija: NLL 16.592437 | kola 262
Test: NLL 16.593277 | kola 262
NEXT: 04 07 08 18 23 25 34
"""



"""
Algoritam za pronalaženje najkraće linearne rekurzije koja opisuje binarni niz. 


- Predstavljam istorijska kola binarnim nizovima prisustva brojeva.
- Berlekamp-Massey otkriva rekurzije pojedinačnih brojeva i njihovih zajedničkih binarnih odnosa.
- Učim pouzdanost rekurzija prema stvarnim narednim kolima.
- Qiskit amplitudama i interferencijom povezujem predikcije rekurzija u raspodelu kombinacija.

Posebnost metode je pronalaženje algebarskih pravila vremenske zavisnosti i provera njihove prediktivne vrednosti, čak i kada pravila nisu savršena.

V1 uči 39 pojedinačnih i 31 zajedničku binarnu rekurziju. 
Njihovu pouzdanost procenjuje hronološki, posle svakog poznatog rezultata.

Qiskit koristi petokubitnu Walsh-Hadamard interferenciju za računanje raspodele zajedničkih XOR odnosa. 
Ta raspodela neposredno utiče na NEXT. Završni dekoder traži globalni dozvoljeni maksimum pomoću dinamičkog programiranja.

Ugrađene provere obuhvataju rekurzije, kvantne amplitude, normalizaciju i izbor maksimuma.
"""
