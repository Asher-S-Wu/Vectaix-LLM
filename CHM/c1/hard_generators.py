"""8 graduate-level deterministic EN+ZH chemistry & crystallography verifiable generators for Vectaix C1 Pro (9B) v2 GRPO.
Extends the base 13 generators to 21 total verifiable quantitative/spectroscopy generators.
"""
import math
import random


def gen_arrhenius_ea(rng: random.Random) -> dict:
    t1 = rng.randint(280, 320)
    t2 = t1 + rng.randint(25, 70)
    ea_kj = round(rng.uniform(35.0, 125.0), 1)
    k1 = round(rng.uniform(0.001, 0.05), 4)
    ratio = math.exp((ea_kj * 1000.0 / 8.31446) * (1.0 / t1 - 1.0 / t2))
    k2 = k1 * ratio
    q = (
        f"A chemical reaction has rate constant k1 = {k1:.4f} s^-1 at T1 = {t1} K and "
        f"k2 = {k2:.5g} s^-1 at T2 = {t2} K. Using R = 8.314 J/(mol·K), calculate the activation energy Ea in kJ/mol "
        "and put the final numerical value inside \\boxed{}."
    )
    return {"question": q, "ground_truth": str(round(ea_kj, 2)), "answer_type": "numeric", "tol": 0.03, "source": "arrhenius_ea"}


def gen_clausius_clapeyron(rng: random.Random) -> dict:
    t1 = rng.randint(310, 380)
    t2 = t1 + rng.randint(15, 45)
    dh_vap = round(rng.uniform(24.0, 52.0), 1)
    p1 = round(rng.uniform(0.4, 1.2), 2)
    p2 = p1 * math.exp((-dh_vap * 1000.0 / 8.31446) * (1.0 / t2 - 1.0 / t1))
    q = (
        f"A pure liquid has vapor pressure P1 = {p1} atm at T1 = {t1} K and molar enthalpy of vaporization "
        f"ΔH_vap = {dh_vap} kJ/mol. Using the Clausius-Clapeyron equation (R = 8.314 J/(mol·K)), "
        f"calculate its vapor pressure P2 in atm at T2 = {t2} K inside \\boxed{{}}."
    )
    return {"question": q, "ground_truth": str(round(p2, 3)), "answer_type": "numeric", "tol": 0.03, "source": "clausius_clapeyron"}


def gen_vant_hoff_k(rng: random.Random) -> dict:
    t1 = rng.randint(290, 330)
    t2 = t1 + rng.randint(30, 90)
    dh = round(rng.choice([-1, 1]) * rng.uniform(18.0, 65.0), 1)
    k1 = round(rng.uniform(0.5, 12.0), 2)
    k2 = k1 * math.exp((-dh * 1000.0 / 8.31446) * (1.0 / t2 - 1.0 / t1))
    q = (
        f"An equilibrium reaction has K1 = {k1} at T1 = {t1} K and standard enthalpy change ΔH° = {dh} kJ/mol "
        f"(assumed constant over temperature). Using the van 't Hoff equation (R = 8.314 J/(mol·K)), "
        f"calculate K2 at T2 = {t2} K and put the number inside \\boxed{{}}."
    )
    return {"question": q, "ground_truth": str(round(k2, 4)), "answer_type": "numeric", "tol": 0.035, "source": "vant_hoff_k"}


def gen_cfse_octahedral(rng: random.Random) -> dict:
    # Octahedral CFSE magnitude in units of Delta_o (negative convention: e.g., -0.4 * n_t2g + 0.6 * n_eg)
    cases = [
        ("d3", "high-spin", -1.2), ("d4", "high-spin", -0.6), ("d4", "low-spin", -1.6),
        ("d5", "high-spin", 0.0), ("d5", "low-spin", -2.0), ("d6", "high-spin", -0.4),
        ("d6", "low-spin", -2.4), ("d7", "high-spin", -0.8), ("d7", "low-spin", -1.8),
        ("d8", "octahedral", -1.2), ("d9", "octahedral", -0.6),
    ]
    d_cfg, spin, coeff = rng.choice(cases)
    delta_o = rng.choice([120, 150, 180, 200, 220, 250, 300])
    cfse_kj = round(coeff * delta_o, 1)
    q = (
        f"An octahedral transition-metal complex has a {d_cfg} {spin} electron configuration with crystal field "
        f"splitting energy Δ_o = {delta_o} kJ/mol. Neglecting pairing energy P, calculate its crystal field "
        "stabilization energy (CFSE = -0.4*n(t2g)*Δ_o + 0.6*n(eg)*Δ_o) in kJ/mol (keep the sign) inside \\boxed{}."
    )
    return {"question": q, "ground_truth": str(cfse_kj), "answer_type": "numeric", "tol": 0.02, "source": "cfse_octahedral"}


def gen_faraday_electrolysis(rng: random.Random) -> dict:
    metals = [
        ("Cu", 63.546, 2, "Cu2+"), ("Ag", 107.868, 1, "Ag+"),
        ("Ni", 58.693, 2, "Ni2+"), ("Al", 26.982, 3, "Al3+"),
        ("Zn", 65.38, 2, "Zn2+"), ("Cr", 51.996, 3, "Cr3+"),
    ]
    sym, mm, n_e, ion = rng.choice(metals)
    curr = round(rng.uniform(1.5, 8.0), 2)
    mins = rng.randint(15, 90)
    mass_g = (curr * mins * 60.0 / 96485.0) * (mm / n_e)
    q = (
        f"A constant current of {curr} A is passed through an aqueous {ion} electrolyte for {mins} minutes "
        f"(Faraday constant F = 96485 C/mol, atomic mass of {sym} = {mm} g/mol). "
        f"Calculate the mass of {sym} metal deposited at the cathode in grams (100% current efficiency) inside \\boxed{{}}."
    )
    return {"question": q, "ground_truth": str(round(mass_g, 3)), "answer_type": "numeric", "tol": 0.02, "source": "faraday_electrolysis"}


def gen_osmotic_pressure(rng: random.Random) -> dict:
    mass_g = round(rng.uniform(0.5, 4.5), 2)
    vol_ml = rng.choice([100, 200, 250, 500])
    mw = round(rng.uniform(800.0, 12000.0), 0)
    temp_k = rng.randint(293, 315)
    molarity = (mass_g / mw) / (vol_ml / 1000.0)
    pi_atm = molarity * 0.082057 * temp_k
    q = (
        f"Dissolving {mass_g} g of a non-electrolyte polymer in water to make {vol_ml} mL of solution produces "
        f"an osmotic pressure Π = {pi_atm:.5f} atm at {temp_k} K (R = 0.08206 L·atm/(mol·K)). "
        "Calculate the molar mass of the polymer in g/mol inside \\boxed{}."
    )
    return {"question": q, "ground_truth": str(round(mw, 1)), "answer_type": "numeric", "tol": 0.025, "source": "osmotic_pressure"}


def gen_xrd_cubic_lattice(rng: random.Random) -> dict:
    hkls = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (1, 1, 0), (2, 1, 1), (3, 1, 1)]
    h, k, l = rng.choice(hkls)
    a = round(rng.uniform(3.5, 6.8), 3)
    lam = 1.5406
    d = a / math.sqrt(h * h + k * k + l * l)
    sin_th = lam / (2.0 * d)
    if sin_th >= 0.92:
        a = 5.431
        d = a / math.sqrt(h * h + k * k + l * l)
        sin_th = lam / (2.0 * d)
    two_theta = 2.0 * math.degrees(math.asin(sin_th))
    if rng.random() < 0.5:
        q = (
            f"A cubic crystal exhibits a first-order powder X-ray diffraction peak for the ({h}{k}{l}) plane at "
            f"2θ = {two_theta:.2f}° using Cu Kα radiation (λ = 1.5406 Å). Calculate the cubic lattice parameter a in Å inside \\boxed{{}}."
        )
        return {"question": q, "ground_truth": str(round(a, 3)), "answer_type": "numeric", "tol": 0.02, "source": "xrd_cubic_a"}
    q = (
        f"A cubic crystal has lattice parameter a = {a:.3f} Å. Using Cu Kα X-rays (λ = 1.5406 Å), "
        f"calculate the first-order Bragg diffraction angle 2θ in degrees for the ({h}{k}{l}) reflection inside \\boxed{{}}."
    )
    return {"question": q, "ground_truth": str(round(two_theta, 2)), "answer_type": "numeric", "tol": 0.02, "source": "xrd_cubic_2theta"}


def gen_zh_arrhenius_vant_hoff(rng: random.Random) -> dict:
    t1 = rng.randint(290, 320)
    t2 = t1 + rng.randint(25, 60)
    ea_kj = round(rng.uniform(40.0, 115.0), 1)
    k1 = round(rng.uniform(0.002, 0.04), 4)
    k2 = k1 * math.exp((ea_kj * 1000.0 / 8.31446) * (1.0 / t1 - 1.0 / t2))
    q = (
        f"已知某化学反应在 T1 = {t1} K 时的速率常数 k1 = {k1:.4f} s^-1，在 T2 = {t2} K 时升至 "
        f"k2 = {k2:.5g} s^-1（取 R = 8.314 J/(mol·K)）。根据阿伦尼乌斯方程计算该反应的活化能 Ea（单位 kJ/mol），并将数值填入 \\boxed{{}}。"
    )
    return {"question": q, "ground_truth": str(round(ea_kj, 2)), "answer_type": "numeric", "tol": 0.03, "source": "zh_arrhenius_ea"}


HARD_GENERATORS = [
    gen_arrhenius_ea,
    gen_clausius_clapeyron,
    gen_vant_hoff_k,
    gen_cfse_octahedral,
    gen_faraday_electrolysis,
    gen_osmotic_pressure,
    gen_xrd_cubic_lattice,
    gen_zh_arrhenius_vant_hoff,
]
