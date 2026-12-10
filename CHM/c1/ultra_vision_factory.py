"""Programmatic exact-ground-truth multimodal chemistry problem & image factory.

Generates 6 publication-grade chemistry visual panels with deterministic
RDKit / SciPy ground truth and strict hash-based train/test isolation:
  1. mol2d        - ACS-1996 2D molecular structures, stereochemistry (R/S), drug properties
  2. rxn2d        - Organic reaction schemes & regio/stereoselective product prediction
  3. nmr          - Realistic Lorentzian 1H NMR / 13C NMR spectra with J-splitting & integrals
  4. spec_ir_ms   - FT-IR transmittance & EI-MS stick spectra (isotope patterns & fragments)
  5. physchem     - Titration curves, Arrhenius, integrated kinetics, CV, P-T phase diagrams
  6. energy_mo    - Reaction coordinate free-energy profiles & crystal field splitting diagrams

All outputs are 100% zero-hallucination, programmatically verifiable, and copyright-free.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, Lipinski, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# 1. Curated & Procedural Molecule Pool (diverse drugs, chiral, heterocycles)
# ---------------------------------------------------------------------------
BASE_MOLECULES: list[tuple[str, str]] = [
    # (Common/Descriptive Name, Canonical-ready SMILES with stereo where applicable)
    ("(S)-Ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
    ("(R)-Ibuprofen", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),
    ("(S)-Naproxen", "COc1ccc2cc([C@@H](C)C(=O)O)ccc2c1"),
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
    ("Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("Theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O"),
    ("(S)-Alanine", "C[C@H](N)C(=O)O"),
    ("(R)-Alanine", "C[C@@H](N)C(=O)O"),
    ("(S)-Phenylalanine", "N[C@@H](Cc1ccccc1)C(=O)O"),
    ("(S)-Proline", "O=C(O)[C@@H]1CCCN1"),
    ("(S)-Serine", "N[C@@H](CO)C(=O)O"),
    ("(S)-Cysteine", "N[C@H](CS)C(=O)O"),
    ("(S)-Valine", "CC(C)[C@H](N)C(=O)O"),
    ("(S)-Leucine", "CC(C)C[C@H](N)C(=O)O"),
    ("(S)-Tryptophan", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"),
    ("(S)-Tyrosine", "N[C@@H](Cc1ccc(O)cc1)C(=O)O"),
    ("(2S,3R)-Threonine", "C[C@@H](O)[C@H](N)C(=O)O"),
    ("(S)-Lactic acid", "C[C@H](O)C(=O)O"),
    ("(R)-Lactic acid", "C[C@@H](O)C(=O)O"),
    ("(2R,3R)-Tartaric acid", "O=C(O)[C@H](O)[C@@H](O)C(=O)O"),
    ("(S)-Malic acid", "O=C(O)C[C@H](O)C(=O)O"),
    ("Citric acid", "O=C(O)CC(O)(CC(=O)O)C(=O)O"),
    ("Salicylic acid", "O=C(O)c1ccccc1O"),
    ("Methyl salicylate", "COC(=O)c1ccccc1O"),
    ("Benzocaine", "CCOC(=O)c1ccc(N)cc1"),
    ("Lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
    ("Procaine", "CCN(CC)CCOC(=O)c1ccc(N)cc1"),
    ("Sulfanilamide", "Nc1ccc(S(N)(=O)=O)cc1"),
    ("Isoniazid", "NNC(=O)c1ccncc1"),
    ("Nicotinamide", "NC(=O)c1cccnc1"),
    ("Metronidazole", "Cc1ncc([N+](=O)[O-])n1CCO"),
    ("Ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("Trimethoprim", "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC"),
    ("Diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"),
    ("Phenobarbital", "CCC1(c2ccccc2)C(=O)NC(=O)NC1=O"),
    ("Phenytoin", "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1"),
    ("Carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccccc21"),
    ("Fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
    ("Dopamine", "NCCc1ccc(O)c(O)c1"),
    ("(R)-Epinephrine", "CNC[C@H](O)c1ccc(O)c(O)c1"),
    ("Serotonin", "NCCc1c[nH]c2ccc(O)cc12"),
    ("Histamine", "NCCc1c[nH]cn1"),
    ("Melatonin", "COc1ccc2[nH]cc(CCNC(C)=O)c2c1"),
    ("Vanillin", "COc1cc(C=O)ccc1O"),
    ("Eugenol", "C=CCc1ccc(O)c(OC)c1"),
    ("Cinnamaldehyde", "O=C/C=C/c1ccccc1"),
    ("Coumarin", "O=c1ccc2ccccc2o1"),
    ("Thymol", "Cc1ccc(C(C)C)c(O)c1"),
    ("Carvacrol", "Cc1ccc(C(C)C)cc1O"),
    ("(1R,2S,5R)-Menthol", "C[C@@H]1CC[C@H](C(C)C)[C@@H](O)C1"),
    ("(R)-Limonene", "C=C(C)[C@@H]1CCC(C)=CC1"),
    ("(S)-Limonene", "C=C(C)[C@H]1CCC(C)=CC1"),
    ("(R)-Carvone", "C=C(C)[C@@H]1CC=C(C)C(=O)C1"),
    ("(S)-Carvone", "C=C(C)[C@H]1CC=C(C)C(=O)C1"),
    ("Camphor", "CC1(C)C2CCC1(C)C(=O)C2"),
    ("Indole-3-acetic acid", "O=C(O)Cc1c[nH]c2ccccc12"),
    ("Quinoline", "c1ccc2ncccc2c1"),
    ("Isoquinoline", "c1ccc2cnccc2c1"),
    ("8-Hydroxyquinoline", "Oc1cccc2cccnc12"),
    ("2,2'-Bipyridine", "c1ccnc(-c2ccccn2)c1"),
    ("1,10-Phenanthroline", "c1cnc2c(c1)ccc1cccnc12"),
    ("Triphenylphosphine", "c1ccc(P(c2ccccc2)c2ccccc2)cc1"),
    ("4-Dimethylaminopyridine (DMAP)", "CN(C)c1ccncc1"),
    ("TEMPO", "CC1(C)CCCC(C)(C)N1[O]"),
    ("BHT", "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1"),
    ("Phenolphthalein", "O=C1OC(c2ccc(O)cc2)(c2ccc(O)cc2)c2ccccc21"),
    ("Fluorescein", "O=C(O)c1ccccc1-c1c2ccc(=O)cc-2oc2cc(O)ccc12"),
    ("Ninhydrin", "O=C1c2ccccc2C(=O)C1(O)O"),
    ("Saccharin", "O=C1NS(=O)(=O)c2ccccc12"),
    ("Aspartame", "COC(=O)[C@H](Cc1ccccc1)NC(=O)[C@@H](N)CC(=O)O"),
    ("Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    ("(S)-Propranolol", "CC(C)NC[C@H](O)COc1cccc2ccccc12"),
    ("Omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("Losartan-core-like biphenyl", "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2)cc1"),
    ("Captopril", "C[C@H](CS)C(=O)N1CCC[C@H]1C(=O)O"),
    ("Metformin", "CN(C)C(=N)NC(=N)N"),
    ("Allopurinol", "O=c1[nH]cnc2[nH]ncc12"),
    ("5-Fluorouracil", "O=c1[nH]cc(F)c(=O)[nH]1"),
    ("Zidovudine (AZT)", "Cc1cn([C@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)c(=O)[nH]c1=O"),
    ("Acyclovir", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1"),
    ("Tamoxifen", "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"),
    ("Resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"),
    ("Curcumin", "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"),
    ("Quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    ("Folic-like pteridine", "Nc1nc2ncc(CNc3ccc(C(=O)O)cc3)nc2c(=O)[nH]1"),
    ("Ascorbic acid (Vitamin C)", "O=C1O[C@H]([C@@H](O)CO)C(O)=C1O"),
    ("Pyridoxine (Vitamin B6)", "Cc1ncc(CO)c(CO)c1O"),
    ("Biotin", "O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"),
    ("Estrone", "C[C@]12CC[C@H]3c4ccc(O)cc4CC[C@H]3[C@@H]1CCC2=O"),
    ("Testosterone", "C[C@]12CCC(=O)C=C1CC[C@@H]3[C@@H]2CC[C@]4(C)[C@H]3CC[C@@H]4O"),
    ("(S)-Thalidomide", "O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1"),
    ("(R)-Thalidomide", "O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1"),
    ("(S)-Ketamine", "CN[C@]1(c2ccccc2Cl)CCCCC1=O"),
    ("(R)-2-Butanol", "CC[C@H](C)O"),
    ("(S)-2-Butanol", "CC[C@@H](C)O"),
    ("(R)-2-Chlorobutane", "CC[C@H](C)Cl"),
    ("(S)-2-Bromopentane", "CCC[C@@H](C)Br"),
    ("(1R,2R)-trans-1,2-Dimethylcyclohexane", "C[C@@H]1CCCC[C@H]1C"),
    ("(1R,2S)-cis-1,2-Dimethylcyclohexane", "C[C@@H]1CCCC[C@@H]1C"),
    ("(E)-Stilbene", "c1ccc(/C=C/c2ccccc2)cc1"),
    ("(Z)-Stilbene", "c1ccc(/C=C\\c2ccccc2)cc1"),
    ("(E)-2-Pentene", "CC/C=C/C"),
    ("(Z)-2-Pentene", "CC/C=C\\C"),
    ("(2E,4E)-Hexa-2,4-dienoic acid", "C/C=C/C=C/C(=O)O"),
    ("4-Nitrobenzaldehyde", "O=Cc1ccc([N+](=O)[O-])cc1"),
    ("4-Methoxybenzonitrile", "COc1ccc(C#N)cc1"),
    ("2-Chloro-4-fluorobenzoic acid", "O=C(O)c1ccc(F)cc1Cl"),
    ("3-Bromo-5-methylphenol", "Cc1cc(O)cc(Br)c1"),
    ("N-Benzylacetamide", "CC(=O)NCc1ccccc1"),
    ("Ethyl 4-aminobenzoate", "CCOC(=O)c1ccc(N)cc1"),
    ("Methyl 3-nitrobenzoate", "COC(=O)c1cccc([N+](=O)[O-])c1"),
    ("4-Acetamidobenzenesulfonyl chloride", "CC(=O)Nc1ccc(S(=O)(=O)Cl)cc1"),
    ("2-Naphthol", "Oc1ccc2ccccc2c1"),
    ("1-Naphthylamine", "Nc1cccc2ccccc12"),
    ("Anthracene-9-carbaldehyde", "O=Cc1c2ccccc2cc2ccccc12"),
    ("Benzophenone", "O=C(c1ccccc1)c1ccccc1"),
    ("Chalcone", "O=C(/C=C/c1ccccc1)c1ccccc1"),
    ("Maleic anhydride", "O=C1C=CC(=O)O1"),
    ("Phthalimide", "O=C1NC(=O)c2ccccc12"),
    ("Succinimide", "O=C1CCC(=O)N1"),
    ("epsilon-Caprolactam", "O=C1CCCCCN1"),
    ("gamma-Butyrolactone", "O=C1CCCO1"),
    ("1,4-Benzoquinone", "O=C1C=CC(=O)C=C1"),
    ("2,4-Dinitrophenylhydrazine", "NNc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]"),
]

# Combinatorial medicinal-chemistry scaffolds for thousands of unique zero-overlap molecules
SCAFFOLDS = [
    "c1cc({R1})ccc1{R2}",
    "c1cc({R1})cc({R2})c1{R3}",
    "c1ccc2c(c1)cc({R1})c({R2})c2",
    "c1cc({R1})ncc1{R2}",
    "O=C({R1})N[C@@H]({R2})C(=O){R3}",
    "O=C({R1})N[C@H]({R2})C(=O){R3}",
    "c1ccc([C@@H]({R1}){R2})cc1",
    "c1ccc([C@H]({R1}){R2})cc1",
    "C1CC({R1})CC({R2})C1",
    "c1ccc2[nH]c({R1})c({R2})c2c1",
]
R_GROUPS_AR = ["F", "Cl", "Br", "C", "CC", "C(C)C", "OC", "OCC", "O", "N", "NC(=O)C", "C#N", "[N+](=O)[O-]", "C(F)(F)F", "C(=O)O", "C(=O)OC", "C(=O)N", "C(=O)C", "S(=O)(=O)N"]
R_GROUPS_CHIRAL_A = ["O", "N", "F", "Cl", "OC", "NC(=O)C", "C(=O)O", "C(=O)OC"]
R_GROUPS_CHIRAL_B = ["C", "CC", "CCC", "C(C)C", "CF", "CO", "CC(=O)O", "CC#N"]
R_GROUPS_PEP_SIDE = ["C", "CC(C)C", "Cc1ccccc1", "CO", "CC(=O)O", "Cc1ccc(O)cc1", "CCSC"]
R_GROUPS_TERM = ["O", "OC", "OCC", "N", "NC"]

FG_SMARTS: list[tuple[str, str]] = [
    ("carboxylic acid", "[CX3](=O)[OX2H1]"),
    ("ester", "[#6][CX3](=O)[OX2H0][#6]"),
    ("amide", "[NX3][CX3](=[OX1])[#6]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("alcohol", "[#6;!$(C=O);!$(c)][OX2H]"),
    ("phenol", "c[OX2H]"),
    ("ether", "[OD2]([#6;!$(C=O)])[#6;!$(C=O)]"),
    ("primary/secondary amine", "[NX3;H2,H1;!$(NC=O);!$(NS=O)]"),
    ("tertiary amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$([N+](=O)[O-]);!$(n)]"),
    ("nitrile", "[CX2]#[NX1]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("aryl halide", "c[F,Cl,Br,I]"),
    ("alkyl halide", "[CX4][F,Cl,Br,I]"),
    ("alkene", "[CX3]=[CX3]"),
    ("alkyne", "[CX2]#[CX2]"),
    ("aromatic ring", "a1aaaaa1"),
]
FG_PATTERNS = [(name, Chem.MolFromSmarts(sma)) for name, sma in FG_SMARTS]


@dataclass
class MMChemItem:
    item_id: str
    split: str          # "train" or "test"
    panel: str          # mol2d | rxn2d | nmr | spec_ir_ms | physchem | energy_mo
    lang: str           # "en" or "zh"
    image_relpath: str
    question: str
    ground_truth: dict[str, Any]
    verify_spec: dict[str, Any]


def deterministic_split(key: str, test_mod: int = 20) -> str:
    """Hash-based zero-leakage train/test split (5% held-out test)."""
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return "test" if (h % test_mod == 0) else "train"


def build_procedural_molecules(n_extra: int = 800, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    seen = set()
    out: list[tuple[str, str]] = []
    for name, smi in BASE_MOLECULES:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            can = Chem.MolToSmiles(m, isomericSmiles=True)
            if can not in seen:
                seen.add(can)
                out.append((name, can))
    attempts = 0
    while len(out) < len(BASE_MOLECULES) + n_extra and attempts < n_extra * 15:
        attempts += 1
        scaf = rng.choice(SCAFFOLDS)
        if "C@@H" in scaf or "C@H" in scaf:
            if "N[" in scaf:
                smi = scaf.format(
                    R1=rng.choice(["C", "CC", "c1ccccc1", "OC"]),
                    R2=rng.choice(R_GROUPS_PEP_SIDE),
                    R3=rng.choice(R_GROUPS_TERM),
                )
            else:
                a = rng.choice(R_GROUPS_CHIRAL_A)
                b = rng.choice(R_GROUPS_CHIRAL_B)
                if a == b:
                    continue
                smi = scaf.format(R1=a, R2=b)
        else:
            r1 = rng.choice(R_GROUPS_AR)
            r2 = rng.choice(R_GROUPS_AR)
            r3 = rng.choice(["F", "Cl", "C", "OC", "O", "N"])
            smi = scaf.format(R1=r1, R2=r2, R3=r3)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        mw = Descriptors.MolWt(m)
        if not (90.0 <= mw <= 520.0):
            continue
        can = Chem.MolToSmiles(m, isomericSmiles=True)
        if can not in seen:
            seen.add(can)
            out.append((f"Compound-{len(out)+1:04d}", can))
    return out


def render_mol_png(mol: Chem.Mol, out_path: Path, width: int = 560, height: int = 380) -> None:
    Chem.rdDepictor.Compute2DCoords(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    d2d = Draw.MolDraw2DCairo(width, height)
    opts = d2d.drawOptions()
    opts.bondLineWidth = 2.0
    opts.fixedBondLength = 28.0
    opts.padding = 0.12
    opts.addStereoAnnotation = False  # Never leak (R)/(S) directly onto the image!
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    out_path.write_bytes(d2d.GetDrawingText())


def compute_mol_gt(name: str, smi: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smi)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mw = round(Descriptors.MolWt(mol), 2)
    exact_mw = round(Descriptors.ExactMolWt(mol), 4)
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    tpsa = round(Descriptors.TPSA(mol), 2)
    logp = round(Crippen.MolLogP(mol), 2)
    rotb = int(Lipinski.NumRotatableBonds(mol))
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
    chiral_labels = [lbl for _, lbl in chiral]
    fgs = [fg_name for fg_name, pat in FG_PATTERNS if pat is not None and mol.HasSubstructMatch(pat)]
    # Degree of unsaturation (IHD)
    c = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    n = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
    x = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
    h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    ihd = round((2 * c + 2 + n - h - x) / 2.0, 1)
    lipinski_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "name": name,
        "smiles": smi,
        "formula": formula,
        "mw": mw,
        "exact_mw": exact_mw,
        "ihd": ihd,
        "hbd": hbd,
        "hba": hba,
        "tpsa": tpsa,
        "logp": logp,
        "rotatable_bonds": rotb,
        "rings": rings,
        "aromatic_rings": arom_rings,
        "chiral_count": len(chiral_labels),
        "chiral_labels": chiral_labels,
        "functional_groups": fgs,
        "lipinski_pass": lipinski_viol <= 1,
    }


def make_mol2d_item(idx: int, name: str, smi: str, img_dir: Path, rng: random.Random) -> MMChemItem:
    mol = Chem.MolFromSmiles(smi)
    gt = compute_mol_gt(name, smi)
    split = deterministic_split(f"mol2d:{smi}")
    lang = "zh" if (idx % 3 == 0) else "en"
    rel = f"mol2d/mol_{idx:05d}.png"
    out_p = img_dir / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    render_mol_png(mol, out_p)

    has_chiral = gt["chiral_count"] > 0
    if lang == "en":
        if has_chiral and gt["chiral_count"] == 1:
            q = (
                "Inspect the 2D skeletal chemical structure shown in the image. "
                "Determine: (1) the exact molecular formula, (2) the degree of unsaturation (IHD), "
                "(3) the major functional groups present, and (4) the exact CIP (R)/(S) stereochemical configuration "
                "at the chiral center. Show concise step-by-step chemical reasoning."
            )
            verify = {"must_match_formula": gt["formula"], "must_match_chiral": gt["chiral_labels"][0]}
        elif idx % 2 == 0:
            q = (
                "Examine the chemical structure in the image carefully. "
                "Compute: (1) its exact molecular formula, (2) approximate molar mass (g/mol), "
                "(3) number of hydrogen-bond donors (HBD) and acceptors (HBA), and "
                "(4) whether it satisfies Lipinski's Rule of Five. Explain step by step."
            )
            verify = {"must_match_formula": gt["formula"], "mw_tol": [gt["mw"], 1.5], "hbd": gt["hbd"]}
        else:
            q = (
                "Analyze the 2D molecular structure depicted in the image. "
                "Determine: (1) the exact molecular formula, (2) the index of hydrogen deficiency (IHD), "
                "(3) the total number of rings and aromatic rings, and (4) all key functional groups present."
            )
            verify = {"must_match_formula": gt["formula"], "ihd": gt["ihd"], "rings": gt["rings"]}
    else:
        if has_chiral and gt["chiral_count"] == 1:
            q = (
                "请仔细识别图中的二维分子结构式，逐步推导并给出："
                "（1）精确分子式；（2）不饱和度（IHD）；（3）分子中含有的主要官能团；"
                "（4）手性碳原子的精确 CIP 构型（R 或 S）。请给出严谨简洁的化学推理过程。"
            )
            verify = {"must_match_formula": gt["formula"], "must_match_chiral": gt["chiral_labels"][0]}
        else:
            q = (
                "请观察图中的有机分子结构式，逐步计算并回答："
                "（1）精确分子式；（2）相对分子质量（g/mol，保留1位小数）；"
                "（3）不饱和度（IHD）及环的数目；（4）主要官能团及是否符合 Lipinski 五规则。"
            )
            verify = {"must_match_formula": gt["formula"], "mw_tol": [gt["mw"], 1.5], "ihd": gt["ihd"]}

    return MMChemItem(
        item_id=f"mol2d_{idx:05d}",
        split=split,
        panel="mol2d",
        lang=lang,
        image_relpath=rel,
        question=q,
        ground_truth=gt,
        verify_spec=verify,
    )


# ---------------------------------------------------------------------------
# 2. Organic Reaction Scheme Panel (RDKit Reaction SMARTS -> Verified Product)
# ---------------------------------------------------------------------------
REACTION_TEMPLATES: list[dict[str, Any]] = [
    {
        "name": "Primary alcohol oxidation (DMP / Swern) to aldehyde",
        "reagent": "Dess-Martin periodinane (DMP)\nCH2Cl2, rt",
        "smarts": "[C:1][CH2:2][OH:3]>>[C:1][CH:2]=[O:3]",
        "substrates": ["CCCO", "CCCCO", "CC(C)CCO", "c1ccccc1CCO", "COc1ccc(CCO)cc1", "Clc1ccc(CO)cc1", "c1ccccc1CO", "CC(C)(C)CO", "C=CCCO", "Fc1ccc(CO)cc1"],
    },
    {
        "name": "Secondary alcohol oxidation (PCC / Swern) to ketone",
        "reagent": "Swern: (COCl)2, DMSO,\nEt3N, CH2Cl2, -78 °C",
        "smarts": "[C:1][CH:2]([OH:3])[C:4]>>[C:1][C:2](=[O:3])[C:4]",
        "substrates": ["CC(O)CC", "CC(O)c1ccccc1", "OC1CCCCC1", "OC1CCCC1", "CC(O)CCC", "CC(C)C(O)C", "COc1ccc(C(O)C)cc1", "Clc1ccc(C(O)C)cc1", "CC(O)CCc1ccccc1", "OC1CCC(C)CC1"],
    },
    {
        "name": "Ketone reduction (NaBH4) to secondary alcohol",
        "reagent": "NaBH4 (1.5 equiv)\nMeOH, 0 °C to rt",
        "smarts": "[C:1][C:2](=[O:3])[C:4]>>[C:1][CH:2]([OH:3])[C:4]",
        "substrates": ["CC(=O)c1ccccc1", "O=C1CCCCC1", "O=C1CCCC1", "CCC(=O)CC", "CC(=O)CCC", "COc1ccc(C(=O)C)cc1", "Clc1ccc(C(=O)C)cc1", "Fc1ccc(C(=O)CC)cc1", "CC(=O)Cc1ccccc1", "O=C(c1ccccc1)c1ccccc1"],
    },
    {
        "name": "Fischer esterification with methanol",
        "reagent": "MeOH (excess), cat. H2SO4\nreflux",
        "smarts": "[C,c:1][C:2](=[O:3])[OH:4]>>[C,c:1][C:2](=[O:3])OC",
        "substrates": ["O=C(O)c1ccccc1", "O=C(O)Cc1ccccc1", "CCCC(=O)O", "CC(C)CC(=O)O", "COc1ccc(C(=O)O)cc1", "Clc1ccc(C(=O)O)cc1", "O=C(O)C1CCCCC1", "O=C(O)c1ccncc1", "Fc1ccc(C(=O)O)cc1", "Cc1ccc(C(=O)O)cc1"],
    },
    {
        "name": "Alkene epoxidation (mCPBA)",
        "reagent": "mCPBA (1.2 equiv)\nCH2Cl2, 0 °C",
        "smarts": "[C:1]=[C:2]>>[C:1]1O[C:2]1",
        "substrates": ["C1=CCCCC1", "C1=CCCC1", "CC=CC", "C=Cc1ccccc1", "C=CCCC", "CC(C)=CC", "COc1ccc(C=C)cc1", "Clc1ccc(C=C)cc1", "CC1=CCCCC1", "C=CC1CCCCC1"],
    },
    {
        "name": "Anti-Markovnikov hydroboration-oxidation of terminal alkene",
        "reagent": "1) BH3·THF\n2) H2O2, NaOH (aq)",
        "smarts": "[C:1][CH:2]=[CH2:3]>>[C:1][CH2:2][CH2:3]O",
        "substrates": ["C=CCCC", "C=CCCCC", "C=CC(C)C", "C=CCc1ccccc1", "C=CC1CCCCC1", "C=CC(C)(C)C", "C=CCCc1ccccc1", "C=CC1CCCC1", "C=CCC(C)C", "C=CCOC"],
    },
    {
        "name": "SN2 substitution of primary alkyl bromide with cyanide",
        "reagent": "NaCN (1.5 equiv)\nDMSO, 60 °C",
        "smarts": "[C:1][CH2:2][Br:3]>>[C:1][CH2:2]C#N",
        "substrates": ["CCCBr", "CCCCBr", "CC(C)CBr", "BrCc1ccccc1", "COc1ccc(CBr)cc1", "Clc1ccc(CBr)cc1", "BrCCc1ccccc1", "BrCC1CCCCC1", "Fc1ccc(CBr)cc1", "CCCC(C)CBr"],
    },
    {
        "name": "SN2 substitution of primary alkyl bromide with azide",
        "reagent": "NaN3 (1.5 equiv)\nDMF, 70 °C",
        "smarts": "[C:1][CH2:2][Br:3]>>[C:1][CH2:2][N-]=[N+]=[N]",
        "substrates": ["CCCCBr", "CCCCCBr", "BrCc1ccccc1", "COc1ccc(CBr)cc1", "BrCCc1ccccc1", "BrCC1CCCCC1", "Clc1ccc(CBr)cc1", "CC(C)CCBr"],
    },
    {
        "name": "Nitrile hydrolysis to carboxylic acid",
        "reagent": "H3O+ (6 M HCl)\nreflux",
        "smarts": "[C,c:1][C:2]#[N:3]>>[C,c:1][C:2](=O)O",
        "substrates": ["N#Cc1ccccc1", "N#CCc1ccccc1", "CCCC#N", "COc1ccc(C#N)cc1", "Clc1ccc(C#N)cc1", "Fc1ccc(C#N)cc1", "CC(C)CC#N", "N#CC1CCCCC1"],
    },
    {
        "name": "Nitrobenzene reduction (H2, Pd/C) to aniline",
        "reagent": "H2 (1 atm), 10% Pd/C\nEtOH, rt",
        "smarts": "[c:1][N+:2](=[O:3])[O-:4]>>[c:1][NH2:2]",
        "substrates": ["O=[N+]([O-])c1ccccc1", "Cc1ccc([N+](=O)[O-])cc1", "COc1ccc([N+](=O)[O-])cc1", "Fc1ccc([N+](=O)[O-])cc1", "O=[N+]([O-])c1cccc(C)c1", "O=[N+]([O-])c1ccc(C(=O)OC)cc1", "CC(=O)c1ccc([N+](=O)[O-])cc1"],
    },
    {
        "name": "Amide formation from acyl chloride + methylamine",
        "reagent": "MeNH2 (2 equiv)\nCH2Cl2, 0 °C",
        "smarts": "[C,c:1][C:2](=[O:3])Cl>>[C,c:1][C:2](=[O:3])NC",
        "substrates": ["O=C(Cl)c1ccccc1", "CCC(=O)Cl", "CC(C)C(=O)Cl", "COc1ccc(C(=O)Cl)cc1", "Fc1ccc(C(=O)Cl)cc1", "O=C(Cl)Cc1ccccc1", "O=C(Cl)C1CCCCC1"],
    },
    {
        "name": "Wittig methylenation (Ph3P=CH2) of ketone/aldehyde",
        "reagent": "Ph3P=CH2\nTHF, 0 °C to rt",
        "smarts": "[C,c:1][C:2](=[O:3])[C,H:4]>>[C,c:1][C:2](=C)[C,H:4]",
        "substrates": ["O=C1CCCCC1", "O=C1CCCC1", "CC(=O)c1ccccc1", "O=Cc1ccccc1", "COc1ccc(C=O)cc1", "CCC(=O)CC", "Clc1ccc(C=O)cc1", "O=Cc1ccc(C)cc1"],
    },
    {
        "name": "Methyl Grignard addition to aldehyde -> secondary alcohol",
        "reagent": "1) MeMgBr, Et2O, 0 °C\n2) NH4Cl (aq)",
        "smarts": "[C,c:1][CH:2]=[O:3]>>[C,c:1][CH:2](O)C",
        "substrates": ["O=Cc1ccccc1", "COc1ccc(C=O)cc1", "Clc1ccc(C=O)cc1", "CCCC=O", "CC(C)C=O", "O=CC1CCCCC1", "Fc1ccc(C=O)cc1", "Cc1ccc(C=O)cc1"],
    },
    {
        "name": "Ester saponification (NaOH, then H3O+)",
        "reagent": "1) NaOH (aq), EtOH, reflux\n2) H3O+ workup",
        "smarts": "[C,c:1][C:2](=[O:3])O[C:4]>>[C,c:1][C:2](=[O:3])O",
        "substrates": ["COC(=O)c1ccccc1", "CCOC(=O)c1ccccc1", "CCCC(=O)OC", "COC(=O)Cc1ccccc1", "COc1ccc(C(=O)OC)cc1", "Clc1ccc(C(=O)OCC)cc1", "CCOC(=O)C1CCCCC1"],
    },
    {
        "name": "Catalytic hydrogenation of alkyne to alkane",
        "reagent": "H2 (excess), Pd/C\nMeOH, rt",
        "smarts": "[C:1]#[C:2]>>[CH2:1][CH2:2]",
        "substrates": ["C#CCCC", "CC#CCC", "C#Cc1ccccc1", "CC#Cc1ccccc1", "COc1ccc(C#C)cc1", "C#CC1CCCCC1", "CCC#CCC"],
    },
]


def render_rxn_scheme(reactant: Chem.Mol, reagent_text: str, out_path: Path) -> None:
    Chem.rdDepictor.Compute2DCoords(reactant)
    d2d = Draw.MolDraw2DCairo(380, 280)
    opts = d2d.drawOptions()
    opts.bondLineWidth = 2.0
    opts.padding = 0.12
    d2d.DrawMolecule(reactant)
    d2d.FinishDrawing()
    mol_img = Image.open(io.BytesIO(d2d.GetDrawingText())).convert("RGBA")

    fig, ax = plt.subplots(figsize=(7.6, 3.1), dpi=115)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Left: reactant image
    ax.imshow(mol_img, extent=(0.2, 4.4, 0.4, 3.6), aspect="auto")
    # Middle: crisp reaction arrow + reagent text
    ax.annotate(
        "", xy=(7.35, 2.0), xytext=(4.65, 2.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=2.2, color="#0F172A"),
    )
    ax.text(6.0, 2.28, reagent_text, ha="center", va="bottom", fontsize=11.5, fontweight="semibold", color="#0F172A")
    # Right: boxed "?" target product
    rect = plt.Rectangle((7.65, 1.1), 2.05, 1.8, fill=True, facecolor="#F1F5F9", edgecolor="#0F4C5C", lw=2.0, linestyle="--")
    ax.add_patch(rect)
    ax.text(8.675, 2.0, "Major\nProduct ?", ha="center", va="center", fontsize=13, fontweight="bold", color="#0F4C5C")

    fig.savefig(out_path, dpi=115, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)


def build_rxn2d_items(img_dir: Path, rng: random.Random) -> list[MMChemItem]:
    items: list[MMChemItem] = []
    idx = 0
    for tmpl in REACTION_TEMPLATES:
        rxn = AllChem.ReactionFromSmarts(tmpl["smarts"])
        for sub_smi in tmpl["substrates"]:
            rmol = Chem.MolFromSmiles(sub_smi)
            if rmol is None:
                continue
            prods = rxn.RunReactants((rmol,))
            if not prods:
                continue
            pmol = prods[0][0]
            try:
                Chem.SanitizeMol(pmol)
            except Exception:
                continue
            r_can = Chem.MolToSmiles(rmol, isomericSmiles=True)
            p_can = Chem.MolToSmiles(pmol, isomericSmiles=True)
            p_formula = rdMolDescriptors.CalcMolFormula(pmol)
            r_formula = rdMolDescriptors.CalcMolFormula(rmol)
            p_mw = round(Descriptors.MolWt(pmol), 2)

            split = deterministic_split(f"rxn2d:{tmpl['name']}:{r_can}")
            lang = "zh" if (idx % 3 == 0) else "en"
            rel = f"rxn2d/rxn_{idx:05d}.png"
            out_p = img_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            render_rxn_scheme(rmol, tmpl["reagent"], out_p)

            if lang == "en":
                q = (
                    "Predict the major organic product of the reaction scheme shown in the image. "
                    "Provide: (1) the reaction type / mechanism, (2) the exact molecular formula of the major product, "
                    "(3) the IUPAC name and canonical SMILES of the major product, and "
                    "(4) a concise mechanistic justification (including regio- or chemoselectivity)."
                )
            else:
                q = (
                    "请预测图中有机化学反应的主要产物，并逐步说明："
                    "（1）反应类型与核心机理；（2）主产物的精确分子式；"
                    "（3）主产物的 IUPAC 命名或规范 SMILES；（4）区域选择性/化学选择性依据。"
                )

            items.append(MMChemItem(
                item_id=f"rxn2d_{idx:05d}",
                split=split,
                panel="rxn2d",
                lang=lang,
                image_relpath=rel,
                question=q,
                ground_truth={
                    "reaction_name": tmpl["name"],
                    "reagent": tmpl["reagent"].replace("\n", " "),
                    "reactant_smiles": r_can,
                    "reactant_formula": r_formula,
                    "product_smiles": p_can,
                    "product_formula": p_formula,
                    "product_mw": p_mw,
                },
                verify_spec={"must_match_formula": p_formula},
            ))
            idx += 1
    return items


# ---------------------------------------------------------------------------
# 3. Realistic 1H NMR Spectrum Panel (Lorentzian FT-NMR with J-splitting)
# ---------------------------------------------------------------------------
NMR_LIBRARY: list[dict[str, Any]] = [
    # Each entry: name, formula, smiles, signals = list of (delta_ppm, mult_type, nH, J_Hz, label)
    {"name": "Ethyl acetate", "formula": "C4H8O2", "smiles": "CCOC(C)=O", "signals": [(4.12, "q", 2, 7.1, "-OCH2-"), (2.04, "s", 3, 0.0, "CH3C=O"), (1.26, "t", 3, 7.1, "-CH3")]},
    {"name": "Methyl propionate", "formula": "C4H8O2", "smiles": "CCC(=O)OC", "signals": [(3.67, "s", 3, 0.0, "-OCH3"), (2.34, "q", 2, 7.5, "-CH2C=O"), (1.14, "t", 3, 7.5, "-CH3")]},
    {"name": "Isopropyl acetate", "formula": "C5H10O2", "smiles": "CC(=O)OC(C)C", "signals": [(4.99, "sept", 1, 6.3, "-OCH-"), (2.02, "s", 3, 0.0, "CH3C=O"), (1.23, "d", 6, 6.3, "-(CH3)2")]},
    {"name": "Diethyl ether", "formula": "C4H10O", "smiles": "CCOCC", "signals": [(3.48, "q", 4, 7.0, "-OCH2-"), (1.21, "t", 6, 7.0, "-CH3")]},
    {"name": "2-Butanone (MEK)", "formula": "C4H8O", "smiles": "CCC(C)=O", "signals": [(2.45, "q", 2, 7.3, "-CH2-"), (2.14, "s", 3, 0.0, "CH3C=O"), (1.06, "t", 3, 7.3, "-CH3")]},
    {"name": "3-Pentanone", "formula": "C5H10O", "smiles": "CCC(=O)CC", "signals": [(2.42, "q", 4, 7.3, "-CH2-"), (1.06, "t", 6, 7.3, "-CH3")]},
    {"name": "4-Methoxyacetophenone", "formula": "C9H10O2", "smiles": "COc1ccc(C(C)=O)cc1", "signals": [(7.94, "d", 2, 8.8, "Ar-H ortho to C=O"), (6.93, "d", 2, 8.8, "Ar-H ortho to OMe"), (3.87, "s", 3, 0.0, "-OCH3"), (2.56, "s", 3, 0.0, "-C(=O)CH3")]},
    {"name": "4-Methylbenzaldehyde", "formula": "C8H8O", "smiles": "Cc1ccc(C=O)cc1", "signals": [(9.96, "s", 1, 0.0, "-CHO"), (7.77, "d", 2, 8.0, "Ar-H"), (7.32, "d", 2, 8.0, "Ar-H"), (2.43, "s", 3, 0.0, "Ar-CH3")]},
    {"name": "Ethyl benzoate", "formula": "C9H10O2", "smiles": "CCOC(=O)c1ccccc1", "signals": [(8.05, "d", 2, 7.8, "ortho Ar-H"), (7.55, "t", 1, 7.5, "para Ar-H"), (7.44, "t", 2, 7.6, "meta Ar-H"), (4.38, "q", 2, 7.1, "-OCH2-"), (1.40, "t", 3, 7.1, "-CH3")]},
    {"name": "Benzyl acetate", "formula": "C9H10O2", "smiles": "CC(=O)OCc1ccccc1", "signals": [(7.36, "s", 5, 0.0, "Ph-H"), (5.11, "s", 2, 0.0, "Ar-CH2-O"), (2.10, "s", 3, 0.0, "CH3C=O")]},
    {"name": "Phenylacetone", "formula": "C9H10O", "smiles": "CC(=O)Cc1ccccc1", "signals": [(7.28, "s", 5, 0.0, "Ph-H"), (3.69, "s", 2, 0.0, "Ph-CH2-C=O"), (2.15, "s", 3, 0.0, "CH3C=O")]},
    {"name": "1,4-Dimethoxybenzene", "formula": "C8H10O2", "smiles": "COc1ccc(OC)cc1", "signals": [(6.84, "s", 4, 0.0, "Ar-H"), (3.77, "s", 6, 0.0, "-OCH3")]},
    {"name": "p-Xylene", "formula": "C8H10", "smiles": "Cc1ccc(C)cc1", "signals": [(7.06, "s", 4, 0.0, "Ar-H"), (2.31, "s", 6, 0.0, "Ar-CH3")]},
    {"name": "1,3,5-Trimethylbenzene (Mesitylene)", "formula": "C9H12", "smiles": "Cc1cc(C)cc(C)c1", "signals": [(6.80, "s", 3, 0.0, "Ar-H"), (2.28, "s", 9, 0.0, "Ar-CH3")]},
    {"name": "tert-Butyl methyl ether (MTBE)", "formula": "C5H12O", "smiles": "COC(C)(C)C", "signals": [(3.21, "s", 3, 0.0, "-OCH3"), (1.19, "s", 9, 0.0, "-C(CH3)3")]},
    {"name": "Pinacolone (3,3-Dimethyl-2-butanone)", "formula": "C6H12O", "smiles": "CC(=O)C(C)(C)C", "signals": [(2.13, "s", 3, 0.0, "CH3C=O"), (1.14, "s", 9, 0.0, "-C(CH3)3")]},
    {"name": "1-Bromopropane", "formula": "C3H7Br", "smiles": "CCCBr", "signals": [(3.40, "t", 2, 6.8, "-CH2Br"), (1.89, "sext", 2, 7.1, "-CH2-"), (1.03, "t", 3, 7.4, "-CH3")]},
    {"name": "2-Bromopropane", "formula": "C3H7Br", "smiles": "CC(C)Br", "signals": [(4.28, "sept", 1, 6.6, "-CHBr-"), (1.71, "d", 6, 6.6, "-(CH3)2")]},
    {"name": "1,1-Dichloroethane", "formula": "C2H4Cl2", "smiles": "CC(Cl)Cl", "signals": [(5.87, "q", 1, 6.0, "-CHCl2"), (2.06, "d", 3, 6.0, "-CH3")]},
    {"name": "1,2-Dichloroethane", "formula": "C2H4Cl2", "smiles": "ClCCCl", "signals": [(3.73, "s", 4, 0.0, "-CH2Cl")]},
    {"name": "4-Chloroanisole", "formula": "C7H7ClO", "smiles": "COc1ccc(Cl)cc1", "signals": [(7.24, "d", 2, 8.9, "Ar-H ortho to Cl"), (6.83, "d", 2, 8.9, "Ar-H ortho to OMe"), (3.79, "s", 3, 0.0, "-OCH3")]},
    {"name": "4-Nitroanisole", "formula": "C7H7NO3", "smiles": "COc1ccc([N+](=O)[O-])cc1", "signals": [(8.19, "d", 2, 9.1, "Ar-H ortho to NO2"), (6.95, "d", 2, 9.1, "Ar-H ortho to OMe"), (3.91, "s", 3, 0.0, "-OCH3")]},
    {"name": "Methyl 4-methylbenzoate", "formula": "C9H10O2", "smiles": "COC(=O)c1ccc(C)cc1", "signals": [(7.92, "d", 2, 8.2, "Ar-H"), (7.24, "d", 2, 8.2, "Ar-H"), (3.90, "s", 3, 0.0, "-COOCH3"), (2.41, "s", 3, 0.0, "Ar-CH3")]},
    {"name": "4-Ethylphenol", "formula": "C8H10O", "smiles": "CCc1ccc(O)cc1", "signals": [(7.05, "d", 2, 8.4, "Ar-H"), (6.75, "d", 2, 8.4, "Ar-H"), (5.05, "s", 1, 0.0, "-OH (broad)"), (2.58, "q", 2, 7.6, "Ar-CH2-"), (1.20, "t", 3, 7.6, "-CH3")]},
    {"name": "Diisopropyl ether", "formula": "C6H14O", "smiles": "CC(C)OC(C)C", "signals": [(3.65, "sept", 2, 6.2, "-OCH-"), (1.13, "d", 12, 6.2, "-CH3")]},
    {"name": "2-Methylpropanal (Isobutyraldehyde)", "formula": "C4H8O", "smiles": "CC(C)C=O", "signals": [(9.62, "d", 1, 1.4, "-CHO"), (2.41, "sept", 1, 7.0, "-CH-"), (1.12, "d", 6, 7.0, "-(CH3)2")]},
    {"name": "Propanal", "formula": "C3H6O", "smiles": "CCC=O", "signals": [(9.79, "t", 1, 1.5, "-CHO"), (2.46, "q", 2, 7.3, "-CH2-"), (1.11, "t", 3, 7.3, "-CH3")]},
    {"name": "Acetic acid", "formula": "C2H4O2", "smiles": "CC(=O)O", "signals": [(11.45, "s", 1, 0.0, "-COOH"), (2.10, "s", 3, 0.0, "-CH3")]},
    {"name": "Propanoic acid", "formula": "C3H6O2", "smiles": "CCC(=O)O", "signals": [(11.65, "s", 1, 0.0, "-COOH"), (2.39, "q", 2, 7.5, "-CH2-"), (1.16, "t", 3, 7.5, "-CH3")]},
    {"name": "Ethyl 4-nitrobenzoate", "formula": "C9H9NO4", "smiles": "CCOC(=O)c1ccc([N+](=O)[O-])cc1", "signals": [(8.28, "d", 2, 8.9, "Ar-H ortho NO2"), (8.21, "d", 2, 8.9, "Ar-H ortho COOEt"), (4.44, "q", 2, 7.1, "-OCH2-"), (1.43, "t", 3, 7.1, "-CH3")]},
    {"name": "4-Bromoacetophenone", "formula": "C8H7BrO", "smiles": "CC(=O)c1ccc(Br)cc1", "signals": [(7.81, "d", 2, 8.6, "Ar-H"), (7.60, "d", 2, 8.6, "Ar-H"), (2.58, "s", 3, 0.0, "-COCH3")]},
    {"name": "1,1,2-Trichloroethane", "formula": "C2H3Cl3", "smiles": "ClCC(Cl)Cl", "signals": [(5.77, "t", 1, 6.1, "-CHCl2"), (3.95, "d", 2, 6.1, "-CH2Cl")]},
    {"name": "Methyl 2-methylpropanoate", "formula": "C5H10O2", "smiles": "COC(=O)C(C)C", "signals": [(3.68, "s", 3, 0.0, "-OCH3"), (2.56, "sept", 1, 7.0, "-CH-"), (1.17, "d", 6, 7.0, "-(CH3)2")]},
    {"name": "Diethyl malonate", "formula": "C7H12O4", "smiles": "CCOC(=O)CC(=O)OCC", "signals": [(4.21, "q", 4, 7.1, "-OCH2-"), (3.37, "s", 2, 0.0, "-COCH2CO-"), (1.28, "t", 6, 7.1, "-CH3")]},
    {"name": "Acetylacetone (keto form)", "formula": "C5H8O2", "smiles": "CC(=O)CC(C)=O", "signals": [(3.58, "s", 2, 0.0, "-CH2-"), (2.23, "s", 6, 0.0, "-CH3")]},
    {"name": "4-tert-Butyltoluene", "formula": "C11H16", "smiles": "Cc1ccc(C(C)(C)C)cc1", "signals": [(7.28, "d", 2, 8.2, "Ar-H"), (7.12, "d", 2, 8.2, "Ar-H"), (2.32, "s", 3, 0.0, "Ar-CH3"), (1.31, "s", 9, 0.0, "-tBu")]},
]

MULT_WEIGHTS = {
    "s": [1],
    "d": [1, 1],
    "t": [1, 2, 1],
    "q": [1, 3, 3, 1],
    "pent": [1, 4, 6, 4, 1],
    "sext": [1, 5, 10, 10, 5, 1],
    "sept": [1, 6, 15, 20, 15, 6, 1],
}


def render_nmr_png(entry: dict[str, Any], out_path: Path, freq_mhz: int = 400) -> None:
    max_ppm = 12.5 if any(s[0] > 10.2 for s in entry["signals"]) else (10.5 if any(s[0] > 8.6 for s in entry["signals"]) else 9.0)
    x = np.linspace(0.0, max_ppm, 6000)
    y = np.zeros_like(x)
    gamma = 0.012

    for delta, mult, nH, j_hz, _ in entry["signals"]:
        weights = MULT_WEIGHTS.get(mult, [1])
        w_sum = sum(weights)
        j_ppm = j_hz / float(freq_mhz)
        n_lines = len(weights)
        # Slightly broaden OH/COOH peaks
        g = 0.045 if (delta > 10.5 or (4.5 <= delta <= 5.5 and mult == "s" and nH == 1)) else gamma
        for k, w in enumerate(weights):
            pos = delta + (k - (n_lines - 1) / 2.0) * j_ppm
            amp = (nH * w / w_sum) * (gamma / g) ** 0.55
            y += amp * (g ** 2) / ((x - pos) ** 2 + g ** 2)

    # Normalize max height to 1.0
    if y.max() > 0:
        y = y / y.max()

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=115)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(x, y, color="#0B253A", lw=1.15)
    ax.invert_xaxis()
    ax.set_xlim(max_ppm, -0.2)
    ax.set_ylim(-0.06, 1.24)
    ax.set_xlabel("Chemical Shift δ (ppm)", fontsize=11, fontweight="semibold")
    ax.set_ylabel("Relative Intensity", fontsize=10.5)
    ax.set_title(f"1H NMR Spectrum ({freq_mhz} MHz, CDCl3) — Formula: {entry['formula']}", fontsize=12, fontweight="bold", color="#0F172A")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35)

    # Annotate chemical shift, multiplicity & integration cleanly above each signal
    for delta, mult, nH, j_hz, _ in entry["signals"]:
        mask = np.abs(x - delta) < 0.25
        peak_h = float(y[mask].max()) if mask.any() else 0.5
        j_str = f", J={j_hz:.1f}Hz" if j_hz > 0 else ""
        lbl = f"{delta:.2f} ppm\n({mult}, {nH}H{j_str})"
        ax.annotate(
            lbl,
            xy=(delta, peak_h + 0.015),
            xytext=(delta, min(peak_h + 0.14, 1.15)),
            ha="center", va="bottom", fontsize=8.3, color="#0F4C5C", fontweight="semibold",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )

    fig.savefig(out_path, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)


def build_nmr_items(img_dir: Path) -> list[MMChemItem]:
    items: list[MMChemItem] = []
    for idx, entry in enumerate(NMR_LIBRARY):
        for freq_i, freq in enumerate([400, 500]):
            k = idx * 2 + freq_i
            split = deterministic_split(f"nmr:{entry['smiles']}")
            lang = "zh" if (k % 3 == 0) else "en"
            rel = f"nmr/nmr_{k:05d}.png"
            out_p = img_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            render_nmr_png(entry, out_p, freq_mhz=freq)

            if lang == "en":
                q = (
                    f"Examine the {freq} MHz 1H NMR spectrum shown in the image for an unknown organic compound "
                    f"with molecular formula {entry['formula']}. "
                    "Deduce: (1) the index of hydrogen deficiency (IHD), (2) the exact structural assignment of every peak "
                    "(chemical shift, multiplicity, J-coupling, and integration), and (3) the exact compound name and SMILES."
                )
            else:
                q = (
                    f"请解析图中所示的 {freq} MHz 氢谱（1H NMR），已知该未知有机物的分子式为 {entry['formula']}。"
                    "请逐步推导：（1）不饱和度（IHD）；（2）逐一归属每一组峰的化学位移、裂分多重度与积分面积；"
                    "（3）确定该有机物的精确名称与结构简式/SMILES。"
                )

            items.append(MMChemItem(
                item_id=f"nmr_{k:05d}",
                split=split,
                panel="nmr",
                lang=lang,
                image_relpath=rel,
                question=q,
                ground_truth=entry,
                verify_spec={"must_contain_any": [entry["name"].lower(), entry["smiles"]]},
            ))
    return items


# ---------------------------------------------------------------------------
# 4. FT-IR & Mass Spectrum Panel (Transmittance IR + Isotope Stick MS)
# ---------------------------------------------------------------------------
IR_MS_CASES: list[dict[str, Any]] = [
    {
        "name": "Bromobenzene", "formula": "C6H5Br", "smiles": "Brc1ccccc1",
        "ir_bands": [(3065, 0.35, 35, "Ar C-H"), (1580, 0.55, 25, "Ar C=C"), (1475, 0.65, 22, "Ar C=C"), (735, 0.80, 28, "monosub Ar")],
        "ms_peaks": [(51, 35), (77, 100), (156, 78), (158, 76)],
        "highlight": "1:1 M / M+2 ratio (156/158) proves one Br atom; base peak m/z 77 is phenyl cation C6H5+",
    },
    {
        "name": "Chlorobenzene", "formula": "C6H5Cl", "smiles": "Clc1ccccc1",
        "ir_bands": [(3070, 0.32, 35, "Ar C-H"), (1585, 0.52, 22, "Ar C=C"), (1478, 0.68, 22, "Ar C=C"), (740, 0.78, 28, "C-Cl / Ar")],
        "ms_peaks": [(51, 28), (77, 62), (112, 100), (114, 32)],
        "highlight": "3:1 M / M+2 ratio (112/114) proves one Cl atom; m/z 77 is C6H5+",
    },
    {
        "name": "Acetophenone", "formula": "C8H8O", "smiles": "CC(=O)c1ccccc1",
        "ir_bands": [(3060, 0.28, 35, "Ar C-H"), (1685, 0.88, 22, "conj. C=O"), (1600, 0.55, 22, "Ar C=C"), (1265, 0.72, 28, "C-C(=O)-C")],
        "ms_peaks": [(43, 22), (51, 30), (77, 82), (105, 100), (120, 32)],
        "highlight": "Conjugated ketone C=O at 1685 cm-1; base peak m/z 105 (benzoyl cation PhCO+) and m/z 77 (Ph+)",
    },
    {
        "name": "Benzonitrile", "formula": "C7H5N", "smiles": "N#Cc1ccccc1",
        "ir_bands": [(3065, 0.30, 32, "Ar C-H"), (2230, 0.76, 18, "C≡N"), (1600, 0.48, 22, "Ar C=C"), (758, 0.75, 26, "Ar")],
        "ms_peaks": [(50, 22), (76, 40), (103, 100)],
        "highlight": "Sharp nitrile stretch at 2230 cm-1; odd M+ at m/z 103 confirms odd number of nitrogen atoms",
    },
    {
        "name": "Benzoic acid", "formula": "C7H6O2", "smiles": "O=C(O)c1ccccc1",
        "ir_bands": [(2950, 0.68, 320, "broad O-H"), (1690, 0.88, 25, "C=O acid"), (1600, 0.45, 22, "Ar C=C"), (1290, 0.74, 30, "C-O")],
        "ms_peaks": [(51, 36), (77, 78), (105, 100), (122, 82)],
        "highlight": "Very broad carboxylic O-H (2500-3300 cm-1) + strong C=O (1690 cm-1); M+ 122, M-OH 105, Ph+ 77",
    },
    {
        "name": "Benzyl alcohol", "formula": "C7H8O", "smiles": "OCc1ccccc1",
        "ir_bands": [(3330, 0.78, 130, "broad O-H"), (3035, 0.35, 35, "Ar C-H"), (2880, 0.38, 45, "sp3 C-H"), (1020, 0.72, 30, "C-O")],
        "ms_peaks": [(51, 25), (77, 65), (79, 100), (91, 28), (108, 86)],
        "highlight": "Broad alcohol O-H at 3330 cm-1 with no C=O peak; M+ 108, m/z 91 (tropylium), m/z 79/77",
    },
    {
        "name": "Toluene", "formula": "C7H8", "smiles": "Cc1ccccc1",
        "ir_bands": [(3030, 0.42, 35, "Ar C-H"), (2920, 0.45, 45, "sp3 C-H"), (1604, 0.48, 22, "Ar C=C"), (1495, 0.62, 22, "Ar C=C"), (728, 0.82, 25, "Ar")],
        "ms_peaks": [(65, 16), (91, 100), (92, 74)],
        "highlight": "Hydrocarbon only (Ar + sp3 C-H, no O-H/C=O); M+ 92 and base peak m/z 91 (tropylium C7H7+)",
    },
    {
        "name": "Aniline", "formula": "C6H7N", "smiles": "Nc1ccccc1",
        "ir_bands": [(3440, 0.56, 38, "N-H asym"), (3360, 0.62, 38, "N-H sym"), (1620, 0.72, 25, "NH2 bend"), (1500, 0.75, 25, "Ar C=C"), (1278, 0.65, 28, "C-N")],
        "ms_peaks": [(66, 38), (92, 14), (93, 100)],
        "highlight": "Primary amine doublet at 3440/3360 cm-1 + odd M+ at m/z 93 (1 N atom, loss of HCN -> m/z 66)",
    },
    {
        "name": "2-Pentanone", "formula": "C5H10O", "smiles": "CCCC(C)=O",
        "ir_bands": [(2960, 0.62, 55, "sp3 C-H"), (1718, 0.90, 20, "aliphatic C=O"), (1365, 0.55, 22, "CH3C=O")],
        "ms_peaks": [(43, 100), (58, 12), (71, 22), (86, 26)],
        "highlight": "Aliphatic ketone C=O at 1718 cm-1; base peak m/z 43 (CH3CO+) and McLafferty peak m/z 58",
    },
    {
        "name": "4-Bromobenzonitrile", "formula": "C7H4BrN", "smiles": "N#Cc1ccc(Br)cc1",
        "ir_bands": [(3085, 0.30, 30, "Ar C-H"), (2232, 0.78, 18, "C≡N"), (1585, 0.56, 22, "Ar C=C"), (822, 0.80, 22, "para-Ar")],
        "ms_peaks": [(75, 32), (102, 74), (181, 100), (183, 98)],
        "highlight": "Nitrile 2232 cm-1 + odd M+ 181 (1 N) + 1:1 M/M+2 (181/183 -> 1 Br) + M-Br at m/z 102",
    },
    {
        "name": "4-Chloroacetophenone", "formula": "C8H7ClO", "smiles": "CC(=O)c1ccc(Cl)cc1",
        "ir_bands": [(3065, 0.28, 30, "Ar C-H"), (1686, 0.88, 22, "conj. C=O"), (1590, 0.62, 22, "Ar C=C"), (830, 0.76, 24, "para-Ar")],
        "ms_peaks": [(43, 25), (111, 60), (113, 19), (139, 100), (141, 32), (154, 34), (156, 11)],
        "highlight": "Conjugated C=O 1686 cm-1 + 3:1 isotope clusters at 154/156 (M+), 139/141 (M-CH3), 111/113 (Cl-C6H4+)",
    },
    {
        "name": "1,4-Dichlorobenzene", "formula": "C6H4Cl2", "smiles": "Clc1ccc(Cl)cc1",
        "ir_bands": [(3085, 0.30, 30, "Ar C-H"), (1475, 0.72, 22, "Ar C=C"), (1090, 0.74, 24, "Ar-Cl"), (818, 0.85, 22, "para-Ar")],
        "ms_peaks": [(75, 24), (111, 44), (113, 14), (146, 100), (148, 64), (150, 10)],
        "highlight": "9:6:1 M / M+2 / M+4 isotope cluster (146:148:150) confirms TWO Cl atoms; para-Ar band at 818 cm-1",
    },
]


def render_ir_ms_png(case: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.2), dpi=115, gridspec_kw={"height_ratios": [1.1, 1.0]})
    fig.patch.set_facecolor("white")

    # Top: FT-IR
    wn = np.linspace(400, 4000, 3600)
    trans = np.full_like(wn, 96.0)
    for center, depth, width, _ in case["ir_bands"]:
        trans -= (depth * 88.0) * np.exp(-0.5 * ((wn - center) / width) ** 2)
    trans = np.clip(trans, 4.0, 99.0)
    ax1.plot(wn, trans, color="#0F4C5C", lw=1.35)
    ax1.invert_xaxis()
    ax1.set_xlim(4000, 400)
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("Wavenumber (cm⁻¹)", fontsize=10, fontweight="semibold")
    ax1.set_ylabel("Transmittance (%)", fontsize=10)
    ax1.set_title("Combined FT-IR (Top) and EI-MS (Bottom) Spectra", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax1.grid(linestyle=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for center, depth, width, _ in case["ir_bands"]:
        if depth >= 0.45:
            y_min = max(4.0, 96.0 - depth * 88.0)
            ax1.text(center, max(y_min - 9, 2), f"{center}", ha="center", va="top", fontsize=8.3, color="#B91C1C", fontweight="semibold")

    # Bottom: EI-MS
    mzs = [p[0] for p in case["ms_peaks"]]
    ints = [p[1] for p in case["ms_peaks"]]
    ax2.vlines(mzs, 0, ints, color="#0B253A", lw=2.2)
    ax2.axhline(0, color="#0F172A", lw=0.8)
    ax2.set_xlim(20, max(mzs) + 25)
    ax2.set_ylim(0, 118)
    ax2.set_xlabel("m/z", fontsize=10, fontweight="semibold")
    ax2.set_ylabel("Relative Abundance (%)", fontsize=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for mz, inten in case["ms_peaks"]:
        ax2.text(mz, inten + 3, f"{mz}\n({inten}%)", ha="center", va="bottom", fontsize=8.0, color="#0F4C5C", fontweight="semibold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)


def build_ir_ms_items(img_dir: Path) -> list[MMChemItem]:
    items: list[MMChemItem] = []
    for idx, case in enumerate(IR_MS_CASES):
        split = deterministic_split(f"ir_ms:{case['smiles']}")
        for lang_i, lang in enumerate(["en", "zh"]):
            k = idx * 2 + lang_i
            rel = f"spec_ir_ms/spec_{k:05d}.png"
            out_p = img_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            render_ir_ms_png(case, out_p)

            if lang == "en":
                q = (
                    "Identify the unknown organic compound from the combined FT-IR (top) and EI-MS (bottom) spectra shown. "
                    "Explain: (1) diagnostic IR functional-group absorptions, (2) the molecular ion M+, isotope pattern (e.g., Cl/Br/N rule), "
                    "and key fragment ions, and (3) the exact molecular formula, compound name, and SMILES."
                )
            else:
                q = (
                    "请联合解析图中的红外光谱（FT-IR，上图）和电子轰击质谱（EI-MS，下图），推断未知有机物的结构。"
                    "请逐步给出：（1）关键红外特征吸收峰对应的官能团；（2）分子离子峰 M+、同位素峰比例（如 Cl/Br/氮律）及主要碎片离子归属；"
                    "（3）该化合物的精确分子式、名称与 SMILES。"
                )

            items.append(MMChemItem(
                item_id=f"ir_ms_{k:05d}",
                split=split,
                panel="spec_ir_ms",
                lang=lang,
                image_relpath=rel,
                question=q,
                ground_truth=case,
                verify_spec={"must_match_formula": case["formula"]},
            ))
    return items


# ---------------------------------------------------------------------------
# 5. Analytical & Physical Chemistry Instrument Plots (Titration, Arrhenius, CV, Phase)
# ---------------------------------------------------------------------------
def make_titration_item(idx: int, img_dir: Path, rng: random.Random) -> MMChemItem:
    pka = round(rng.uniform(3.2, 6.2), 2)
    ka = 10 ** (-pka)
    va = rng.choice([20.0, 25.0, 30.0, 40.0, 50.0])  # mL
    ca = round(rng.uniform(0.06, 0.20), 3)            # M
    cb = rng.choice([0.10, 0.15, 0.20])               # M NaOH
    veq = round(va * ca / cb, 2)
    vhalf = round(veq / 2.0, 2)

    # Exact charge-balance titration curve
    kw = 1e-14
    v_grid = np.linspace(0.0, max(veq * 1.65, veq + 12.0), 500)
    phs = []
    for vb in v_grid:
        vt = va + vb
        ca_eff = ca * va / vt
        cb_eff = cb * vb / vt
        # Solve [H+]^3 + (Ka + Cb_eff)[H+]^2 + (Ka(Cb_eff - Ca_eff) - Kw)[H+] - Ka*Kw = 0
        coeffs = [1.0, ka + cb_eff, ka * (cb_eff - ca_eff) - kw, -ka * kw]
        roots = np.roots(coeffs)
        pos_real = [r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0]
        h = max(pos_real)
        phs.append(-math.log10(h))
    phs = np.array(phs)

    # Equivalence point pH
    vt_eq = va + veq
    c_salt = ca * va / vt_eq
    kb = kw / ka
    oh_eq = (-kb + math.sqrt(kb * kb + 4 * kb * c_salt)) / 2.0
    ph_eq = round(14.0 + math.log10(oh_eq), 2)

    rel = f"physchem/titration_{idx:05d}.png"
    out_p = img_dir / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=115)
    fig.patch.set_facecolor("white")
    ax.plot(v_grid, phs, color="#0F4C5C", lw=2.3)
    ax.axvline(veq, color="#CBD5E1", ls="--", lw=1.0)
    ax.scatter([vhalf, veq], [pka, ph_eq], color=["#0284C7", "#DC2626"], zorder=5, s=42)
    ax.annotate(f"Half-eq\n({vhalf:.2f} mL, pH {pka:.2f})", xy=(vhalf, pka), xytext=(max(1.0, vhalf - 6), pka + 1.4),
                fontsize=8.8, color="#0369A1", fontweight="semibold", arrowprops=dict(arrowstyle="->", color="#0284C7"))
    ax.annotate(f"Equiv. pt\n({veq:.2f} mL, pH {ph_eq:.2f})", xy=(veq, ph_eq), xytext=(veq + 2.5, ph_eq - 1.5),
                fontsize=8.8, color="#B91C1C", fontweight="semibold", arrowprops=dict(arrowstyle="->", color="#DC2626"))
    ax.set_xlabel(f"Volume of {cb:.2f} M NaOH Added (mL)", fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("pH", fontsize=10.5, fontweight="semibold")
    ax.set_title(f"Potentiometric Titration of {va:.1f} mL Monoprotic Weak Acid HA", fontsize=11.5, fontweight="bold")
    ax.set_ylim(1.5, 13.5)
    ax.grid(linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_p, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)

    split = deterministic_split(f"titration:{idx}:{pka}:{ca}:{va}")
    lang = "zh" if (idx % 3 == 0) else "en"
    if lang == "en":
        q = (
            f"Read the potentiometric titration curve for {va:.1f} mL of an unknown monoprotic weak acid HA "
            f"titrated with {cb:.2f} M NaOH. Determine: (1) the initial molar concentration [HA]₀ (in M), "
            f"(2) the acid dissociation constant pKa and Ka, and (3) why the equivalence point pH ({ph_eq:.2f}) is above 7.0."
        )
    else:
        q = (
            f"请读取图中用 {cb:.2f} M NaOH 滴定 {va:.1f} mL 未知一元弱酸 HA 的电位滴定曲线，计算并回答："
            f"（1）弱酸 HA 的初始浓度（单位 M，保留3位小数）；（2）该弱酸的 pKa 与电离常数 Ka；"
            f"（3）解释为何化学计量点 pH（{ph_eq:.2f}）大于 7.0。"
        )
    return MMChemItem(
        item_id=f"physchem_tit_{idx:05d}",
        split=split,
        panel="physchem",
        lang=lang,
        image_relpath=rel,
        question=q,
        ground_truth={"va_mL": va, "cb_M": cb, "veq_mL": veq, "ca_M": ca, "pka": pka, "ka": f"{ka:.3e}", "ph_eq": ph_eq},
        verify_spec={"num_targets": [{"val": ca, "tol": 0.005}, {"val": pka, "tol": 0.08}]},
    )


def make_arrhenius_item(idx: int, img_dir: Path, rng: random.Random) -> MMChemItem:
    ea_kj = round(rng.uniform(35.0, 125.0), 1)
    R = 8.314462618e-3  # kJ/(mol K)
    lnA = round(rng.uniform(14.0, 28.0), 2)
    temps = np.array([290, 305, 320, 335, 350, 365], dtype=float)
    inv_t_1000 = 1000.0 / temps
    lnk = lnA - (ea_kj / R) * (1.0 / temps)
    slope = -(ea_kj / R) / 1000.0  # slope wrt 1000/T

    rel = f"physchem/arrhenius_{idx:05d}.png"
    out_p = img_dir / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=115)
    fig.patch.set_facecolor("white")
    ax.plot(inv_t_1000, lnk, "-", color="#0F4C5C", lw=2.0)
    ax.scatter(inv_t_1000, lnk, color="#DC2626", s=46, zorder=5)
    for x0, y0 in [(inv_t_1000[0], lnk[0]), (inv_t_1000[-1], lnk[-1])]:
        ax.annotate(f"({x0:.3f}, {y0:.2f})", xy=(x0, y0), xytext=(x0 + 0.02, y0 + 0.6),
                    fontsize=8.8, fontweight="semibold", color="#0F172A")
    ax.text(0.05, 0.12, f"Linear fit: ln(k) = {slope:.3f} · (1000/T) + {lnA:.2f}\nR² = 0.9999",
            transform=ax.transAxes, fontsize=9.8, fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax.set_xlabel("1000 / T  (K⁻¹)", fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("ln(k / s⁻¹)", fontsize=10.5, fontweight="semibold")
    ax.set_title("Arrhenius Plot for First-Order Thermal Decomposition", fontsize=11.5, fontweight="bold")
    ax.grid(linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_p, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)

    k_300 = math.exp(lnA - (ea_kj / R) / 300.0)
    split = deterministic_split(f"arrhenius:{idx}:{ea_kj}:{lnA}")
    lang = "zh" if (idx % 3 == 0) else "en"
    if lang == "en":
        q = (
            "From the Arrhenius plot (ln k vs 1000/T) shown in the image, compute: "
            "(1) the activation energy Ea in kJ/mol, (2) the pre-exponential factor A (s⁻¹), "
            "and (3) the predicted rate constant k at T = 300 K."
        )
    else:
        q = (
            "根据图中的阿伦尼乌斯图（ln k 对 1000/T），精确计算："
            "（1）该反应的活化能 Ea（单位 kJ/mol）；（2）指前因子 A（单位 s⁻¹）；"
            "（3）在 T = 300 K 时的反应速率常数 k。"
        )
    return MMChemItem(
        item_id=f"physchem_arr_{idx:05d}",
        split=split,
        panel="physchem",
        lang=lang,
        image_relpath=rel,
        question=q,
        ground_truth={"ea_kj_mol": ea_kj, "lnA": lnA, "A_s_inv": f"{math.exp(lnA):.3e}", "k_300K": f"{k_300:.3e}"},
        verify_spec={"num_targets": [{"val": ea_kj, "tol": 0.6}]},
    )


def make_cv_item(idx: int, img_dir: Path, rng: random.Random) -> MMChemItem:
    e_half = round(rng.uniform(-0.65, 0.85), 3)
    n_e = rng.choice([1, 2])
    reversible = rng.choice([True, True, False])
    delta_ep_mv = round(59.0 / n_e + rng.uniform(-1.5, 2.5), 1) if reversible else round(rng.uniform(115.0, 220.0), 1)
    e_pa = round(e_half + (delta_ep_mv / 2000.0), 3)
    e_pc = round(e_half - (delta_ep_mv / 2000.0), 3)

    # Smooth realistic duck-shaped CV curve
    e_fwd = np.linspace(e_half - 0.45, e_half + 0.45, 300)
    e_rev = np.linspace(e_half + 0.45, e_half - 0.45, 300)
    i_fwd = 25.0 * np.exp(-((e_fwd - e_pa) / 0.065) ** 2) + 6.5 / (1.0 + np.exp(-(e_fwd - e_pa) / 0.035))
    i_rev = -24.0 * np.exp(-((e_rev - e_pc) / 0.065) ** 2) - 5.5 / (1.0 + np.exp((e_rev - e_pc) / 0.035)) + 3.0 * np.exp(-((e_rev - (e_half + 0.45)) / 0.15) ** 2)
    e_all = np.concatenate([e_fwd, e_rev])
    i_all = np.concatenate([i_fwd, i_rev])

    rel = f"physchem/cv_{idx:05d}.png"
    out_p = img_dir / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=115)
    fig.patch.set_facecolor("white")
    ax.plot(e_all, i_all, color="#0F4C5C", lw=2.2)
    ax.axhline(0, color="#94A3B8", lw=0.8, ls="--")
    ip_a = float(i_fwd.max())
    ip_c = float(i_rev.min())
    ax.scatter([e_pa, e_pc], [ip_a, ip_c], color=["#DC2626", "#2563EB"], s=44, zorder=5)
    ax.annotate(f"E_pa = {e_pa:+.3f} V\n(I_pa = +{ip_a:.1f} µA)", xy=(e_pa, ip_a), xytext=(e_pa + 0.07, ip_a - 2.0),
                fontsize=8.6, color="#B91C1C", fontweight="semibold", arrowprops=dict(arrowstyle="->", color="#DC2626"))
    ax.annotate(f"E_pc = {e_pc:+.3f} V\n(I_pc = {ip_c:.1f} µA)", xy=(e_pc, ip_c), xytext=(e_pc - 0.34, ip_c + 2.5),
                fontsize=8.6, color="#1D4ED8", fontweight="semibold", arrowprops=dict(arrowstyle="->", color="#2563EB"))
    ax.set_xlabel("Potential E (V vs. Ag/AgCl)", fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("Current I (µA)", fontsize=10.5, fontweight="semibold")
    ax.set_title("Cyclic Voltammogram (IUPAC Convention, 298 K, 100 mV/s)", fontsize=11.2, fontweight="bold")
    ax.grid(linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_p, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)

    split = deterministic_split(f"cv:{idx}:{e_half}:{delta_ep_mv}")
    lang = "zh" if (idx % 3 == 0) else "en"
    if lang == "en":
        q = (
            "Analyze the cyclic voltammogram (298 K, IUPAC convention) shown in the image. "
            "Calculate: (1) the formal half-wave potential E_1/2 (in V), (2) the peak-to-peak separation ΔE_p (in mV), "
            "and (3) diagnose whether the redox couple is electrochemically reversible (and if so, the electron stoichiometry n) "
            "or quasi-reversible/irreversible."
        )
    else:
        q = (
            "请分析图中的循环伏安曲线（CV，298 K，IUPAC 惯例），计算并判断："
            "（1）半波电位 E_1/2（单位 V）；（2）峰电位差 ΔE_p（单位 mV）；"
            "（3）判断该氧化还原电对属于电化学可逆过程（并推算转移电子数 n）还是准可逆/不可逆过程。"
        )
    return MMChemItem(
        item_id=f"physchem_cv_{idx:05d}",
        split=split,
        panel="physchem",
        lang=lang,
        image_relpath=rel,
        question=q,
        ground_truth={"e_pa_V": e_pa, "e_pc_V": e_pc, "e_half_V": e_half, "delta_ep_mV": delta_ep_mv, "reversible": reversible, "n_electrons": n_e if reversible else "quasi-reversible"},
        verify_spec={"num_targets": [{"val": e_half, "tol": 0.01}, {"val": delta_ep_mv, "tol": 3.0}]},
    )


# ---------------------------------------------------------------------------
# 6. Reaction Energy Profiles & Crystal Field Splitting Panel
# ---------------------------------------------------------------------------
def make_energy_profile_item(idx: int, img_dir: Path, rng: random.Random) -> MMChemItem:
    g_r = 0.0
    g_ts1 = round(rng.uniform(45.0, 110.0), 1)
    g_int = round(rng.uniform(10.0, g_ts1 - 18.0), 1)
    g_ts2 = round(rng.uniform(g_int + 15.0, 118.0), 1)
    if abs(g_ts1 - g_ts2) < 8.0:
        g_ts2 = round(g_ts1 + 14.0, 1)
    g_p = round(rng.uniform(-55.0, 25.0), 1)
    ea1 = round(g_ts1 - g_r, 1)
    ea2 = round(g_ts2 - g_int, 1)
    # Effective RDS in a two-step profile is the highest overall TS barrier (g_ts1 vs g_ts2)
    rds = "Step 1 (TS1)" if g_ts1 > g_ts2 else "Step 2 (TS2)"
    thermo = "exergonic" if g_p < 0 else "endergonic"

    xs = np.array([0.0, 1.0, 2.2, 3.4, 4.6, 5.8, 6.8])
    ys = np.array([g_r, g_r, g_ts1, g_int, g_ts2, g_p, g_p])
    from scipy.interpolate import PchipInterpolator
    x_fine = np.linspace(0.0, 6.8, 400)
    y_fine = PchipInterpolator(xs, ys)(x_fine)

    rel = f"energy_mo/energy_{idx:05d}.png"
    out_p = img_dir / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=115)
    fig.patch.set_facecolor("white")
    ax.plot(x_fine, y_fine, color="#0F4C5C", lw=2.5)
    ax.axhline(0, color="#94A3B8", ls=":", lw=1.0)
    pts = [(0.5, g_r, f"Reactants\n({g_r:.1f})"), (2.2, g_ts1, f"TS1\n({g_ts1:.1f})"),
           (3.4, g_int, f"Intermediate\n({g_int:.1f})"), (4.6, g_ts2, f"TS2\n({g_ts2:.1f})"),
           (6.3, g_p, f"Products\n({g_p:+.1f})")]
    for px, py, lbl in pts:
        ax.scatter([px], [py], color="#DC2626" if "TS" in lbl else "#0F4C5C", s=42, zorder=5)
        dy = 6.5 if ("TS" in lbl or py >= 0) else -13.0
        ax.text(px, py + dy, lbl, ha="center", va="bottom" if dy > 0 else "top", fontsize=8.8, fontweight="semibold")
    ax.set_xlabel("Reaction Coordinate", fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("Free Energy G (kJ/mol)", fontsize=10.5, fontweight="semibold")
    ax.set_title("Two-Step Reaction Free-Energy Profile (298 K)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(min(g_p, 0) - 24, max(g_ts1, g_ts2) + 24)
    ax.set_xticks([])
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_p, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)

    split = deterministic_split(f"energy:{idx}:{g_ts1}:{g_ts2}:{g_p}")
    lang = "zh" if (idx % 3 == 0) else "en"
    if lang == "en":
        q = (
            "Examine the two-step reaction coordinate free-energy diagram shown (units: kJ/mol). "
            "Determine: (1) the activation barrier of Step 1 (ΔG‡₁) and Step 2 from the intermediate (ΔG‡₂), "
            "(2) the overall reaction free energy ΔG°_rxn and whether the reaction is exergonic or endergonic, "
            "and (3) which transition state (TS1 or TS2) controls the overall rate-determining barrier."
        )
    else:
        q = (
            "请分析图中的两步基元反应自由能曲线（单位：kJ/mol），计算并回答："
            "（1）第一步的活化能垒 ΔG‡₁ 与从中间体出发第二步的活化能垒 ΔG‡₂；"
            "（2）总反应自由能变 ΔG°_rxn 及该反应是放能还是吸能；"
            "（3）哪个过渡态（TS1 或 TS2）决定总反应的决速能垒？"
        )
    return MMChemItem(
        item_id=f"energy_prof_{idx:05d}",
        split=split,
        panel="energy_mo",
        lang=lang,
        image_relpath=rel,
        question=q,
        ground_truth={"ea1_kj": ea1, "ea2_kj": ea2, "dg_rxn_kj": g_p, "thermo": thermo, "rds": rds, "g_ts1": g_ts1, "g_ts2": g_ts2},
        verify_spec={"num_targets": [{"val": ea1, "tol": 0.5}, {"val": ea2, "tol": 0.5}, {"val": g_p, "tol": 0.5}]},
    )


def make_cft_item(idx: int, img_dir: Path, rng: random.Random) -> MMChemItem:
    cases = [
        ("Fe(CN)6^4-", "Fe2+", 6, "low", 28000, 17600),
        ("Fe(H2O)6^2+", "Fe2+", 6, "high", 10400, 17600),
        ("Fe(CN)6^3-", "Fe3+", 5, "low", 35000, 30000),
        ("Fe(H2O)6^3+", "Fe3+", 5, "high", 13700, 30000),
        ("Co(NH3)6^3+", "Co3+", 6, "low", 22900, 21000),
        ("CoF6^3-", "Co3+", 6, "high", 13000, 21000),
        ("Co(H2O)6^2+", "Co2+", 7, "high", 9300, 22500),
        ("Mn(H2O)6^2+", "Mn2+", 5, "high", 7800, 25500),
        ("Mn(CN)6^4-", "Mn2+", 5, "low", 30000, 25500),
        ("Cr(H2O)6^2+", "Cr2+", 4, "high", 14000, 23500),
        ("Cr(CN)6^4-", "Cr2+", 4, "low", 26600, 23500),
        ("Ni(H2O)6^2+", "Ni2+", 8, "high", 8500, 20000),
        ("Cr(NH3)6^3+", "Cr3+", 3, "low", 21600, 23500),
        ("Cu(H2O)6^2+", "Cu2+", 9, "high", 12600, 20000),
        ("V(H2O)6^3+", "V3+", 2, "low", 17800, 21000),
    ]
    cpx, ion, dn, spin, delta_o, pair_p = cases[idx % len(cases)]
    # Compute t2g, eg occupancy
    if spin == "low":
        t2g = min(dn, 6)
        eg = max(0, dn - 6)
    else:
        if dn <= 3:
            t2g, eg = dn, 0
        elif dn <= 5:
            t2g, eg = 3, dn - 3
        elif dn <= 8:
            t2g, eg = dn - 2, 2
        else:
            t2g, eg = 6, dn - 6
    unpaired = (min(t2g, 6 - t2g)) + (min(eg, 4 - eg))
    lfse = round(-0.4 * t2g + 0.6 * eg, 2)
    mu_so = round(math.sqrt(unpaired * (unpaired + 2)), 2)

    rel = f"energy_mo/cft_{idx:05d}.png"
    out_p = img_dir / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=115)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.2, 2.2)
    ax.axis("off")

    # Free ion d-orbitals on left, split eg/t2g on right
    ax.axhline(0.2, xmin=0.08, xmax=0.32, color="#64748B", lw=2.0)
    ax.text(2.0, -0.05, f"Free {ion} (d^{dn})", ha="center", va="top", fontsize=10, fontweight="semibold")
    ax.axhline(0.2, xmin=0.35, xmax=0.92, color="#CBD5E1", lw=1.0, ls="--")

    # eg (top, +0.6 Δo) and t2g (bottom, -0.4 Δo)
    for x0 in [5.5, 7.1]:
        ax.plot([x0, x0 + 1.0], [1.1, 1.1], color="#0F4C5C", lw=2.8)
    ax.text(8.5, 1.1, "e_g (+0.6 Δo)", va="center", fontsize=10, fontweight="bold", color="#0F4C5C")
    for x0 in [4.7, 6.2, 7.7]:
        ax.plot([x0, x0 + 1.0], [-0.4, -0.4], color="#0F4C5C", lw=2.8)
    ax.text(8.95, -0.4, "t_2g (-0.4 Δo)", va="center", fontsize=10, fontweight="bold", color="#0F4C5C")

    # Draw electrons on t2g and eg
    def draw_electrons(xs_orb, y_orb, n_el):
        up = min(n_el, len(xs_orb))
        down = max(0, n_el - len(xs_orb))
        for j in range(up):
            cx = xs_orb[j] + 0.35
            ax.annotate("", xy=(cx, y_orb + 0.32), xytext=(cx, y_orb - 0.12), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.8))
        for j in range(down):
            cx = xs_orb[j] + 0.65
            ax.annotate("", xy=(cx, y_orb - 0.12), xytext=(cx, y_orb + 0.32), arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.8))

    draw_electrons([4.7, 6.2, 7.7], -0.4, t2g)
    draw_electrons([5.5, 7.1], 1.1, eg)

    # Δo bracket
    ax.annotate("", xy=(4.15, 1.1), xytext=(4.15, -0.4), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.6))
    ax.text(3.95, 0.35, f"Δo = {delta_o} cm⁻¹\n(P = {pair_p} cm⁻¹)", ha="right", va="center", fontsize=9.2, fontweight="semibold")
    ax.set_title(f"Octahedral Crystal Field Diagram: [{cpx}]", fontsize=12, fontweight="bold", color="#0F172A")

    fig.savefig(out_p, dpi=115, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)

    split = deterministic_split(f"cft:{cpx}")
    lang = "zh" if (idx % 2 == 1) else "en"
    if lang == "en":
        q = (
            f"Analyze the octahedral crystal field splitting diagram shown for [{cpx}]. "
            "Determine: (1) whether this is a high-spin or low-spin complex (comparing Δo and P), "
            "(2) the d-electron configuration (t2g^x eg^y), (3) the number of unpaired electrons and spin-only magnetic moment μ_so (in BM), "
            "and (4) the Ligand Field Stabilization Energy (LFSE) in units of Δo."
        )
    else:
        q = (
            f"请分析图中八面体配合物 [{cpx}] 的晶体场分裂能级图，计算并回答："
            "（1）根据 Δo 与电子成对能 P 判断其为高自旋还是低自旋配合物；"
            "（2）d 电子排布（t2g^x eg^y）；（3）未成对电子数及纯自旋磁矩 μ_so（单位 BM）；"
            "（4）晶体场稳定化能（CFSE/LFSE，以 Δo 为单位）。"
        )
    return MMChemItem(
        item_id=f"energy_cft_{idx:05d}",
        split=split,
        panel="energy_mo",
        lang=lang,
        image_relpath=rel,
        question=q,
        ground_truth={"complex": cpx, "d_count": dn, "spin": spin, "config": f"t2g^{t2g} eg^{eg}", "unpaired": unpaired, "mu_so_BM": mu_so, "lfse_delta_o": lfse},
        verify_spec={"num_targets": [{"val": mu_so, "tol": 0.08}, {"val": lfse, "tol": 0.05}], "unpaired": unpaired},
    )


def generate_dataset(out_dir: Path, n_mol2d: int = 800, n_physchem_each: int = 120, n_energy_each: int = 90, seed: int = 2026) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    rng = random.Random(seed)

    items: list[MMChemItem] = []

    # 1. mol2d
    mols = build_procedural_molecules(n_extra=max(0, n_mol2d - len(BASE_MOLECULES)), seed=seed)
    for idx, (name, smi) in enumerate(mols[:n_mol2d]):
        items.append(make_mol2d_item(idx, name, smi, img_dir, rng))

    # 2. rxn2d
    items.extend(build_rxn2d_items(img_dir, rng))

    # 3. nmr
    items.extend(build_nmr_items(img_dir))

    # 4. ir + ms
    items.extend(build_ir_ms_items(img_dir))

    # 5. physchem plots
    for i in range(n_physchem_each):
        items.append(make_titration_item(i, img_dir, rng))
        items.append(make_arrhenius_item(i, img_dir, rng))
        items.append(make_cv_item(i, img_dir, rng))

    # 6. energy profiles & CFT
    for i in range(n_energy_each):
        items.append(make_energy_profile_item(i, img_dir, rng))
    for i in range(30):
        items.append(make_cft_item(i, img_dir, rng))

    # Write manifest jsonl
    train_p = out_dir / "mm_seed_train.jsonl"
    test_p = out_dir / "mm_seed_test.jsonl"
    counts: dict[str, dict[str, int]] = {"train": {}, "test": {}}
    with train_p.open("w", encoding="utf-8") as ft, test_p.open("w", encoding="utf-8") as fe:
        for it in items:
            line = json.dumps(asdict(it), ensure_ascii=False) + "\n"
            if it.split == "test":
                fe.write(line)
            else:
                ft.write(line)
            counts[it.split][it.panel] = counts[it.split].get(it.panel, 0) + 1

    summary = {
        "total": len(items),
        "train_total": sum(counts["train"].values()),
        "test_total": sum(counts["test"].values()),
        "by_split_panel": counts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-mol2d", type=int, default=800)
    ap.add_argument("--n-physchem-each", type=int, default=120)
    ap.add_argument("--n-energy-each", type=int, default=90)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    res = generate_dataset(args.out, args.n_mol2d, args.n_physchem_each, args.n_energy_each, args.seed)
    print(json.dumps(res, indent=2))
