"""ChimeraX pipeline worker script"""

#add comments

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from chimerax.atomic import AtomicStructure, Residue
from chimerax.core.commands import run
from chimerax.hbonds import find_hbonds, rec_angle_slop, rec_dist_slop
from chimerax.mmcif import get_cif_tables


WATER_NAMES = {"HOH", "WAT", "DOD"}
ATOM_FIELDS = ["serial", "chain", "residue_name", "residue_number", "insertion_code"]

ATOM_COLUMNS = [
    "atom_id", "stable_atom_id", "model", "serial", "chain", "residue_name",
    "residue_number", "insertion_code", "atom_name", "element", "alt_loc",
    "occupancy", "x", "y", "z", "is_hydrogen",
]
COVALENT_COLUMNS = [
    "bond_id", "model",
    *[f"{p}_{f}" for p in ("atom1", "atom2") for f in [*ATOM_FIELDS, "name", "element"]],
    "bond_length_A", "same_residue", "contains_hydrogen", "bond_order", "is_aromatic",
    "annotation_source", "is_disulfide", "disulfide_in_input",
]
HYDROGEN_COLUMNS = [
    "model",
    *[f"{p}_{f}" for p in ("donor", "hydrogen", "acceptor")
      for f in [*ATOM_FIELDS, "atom_name", "element"]],
    "donor_acceptor_distance_A", "hydrogen_acceptor_distance_A",
    "donor_hydrogen_acceptor_angle_deg", "same_residue", "same_chain", "involves_water",
    "criteria", "donor_hybridization", "acceptor_hybridization", "acceptor_base_atom",
    "mayo_energy_kcal_mol", "retained", "energy_note",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def command_path(path: Path) -> str:
    """Quote a filesystem path for use in a ChimeraX text command."""
    return json.dumps(str(path))


def model_label(structure: AtomicStructure) -> str:
    return ".".join(str(part) for part in structure.id)


def display_chain_id(chain_id: str) -> str:
    """Give blank chain IDs a selectable, printable representation."""
    return chain_id.strip() or "_"


def insertion_code(residue) -> str:
    return str(getattr(residue, "insertion_code", "")).strip()


def residue_id(residue) -> str:
    return (f"{display_chain_id(residue.chain_id)}:{residue.number}"
            f"{insertion_code(residue)}:{residue.name}")


def stable_atom_id(structure: AtomicStructure, atom) -> str:
    alt_loc = str(getattr(atom, "alt_loc", "")).strip() or "."
    return f"{model_label(structure)}:{residue_id(atom.residue)}:{atom.name}:{alt_loc}"


def is_hydrogen(atom) -> bool:
    return atom.element.number == 1


def is_water(residue) -> bool:
    categories = {atom.structure_category for atom in residue.atoms}
    return residue.name in Residue.water_res_names or "solvent" in categories


def residue_sort_value(value):
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def xyz(atom) -> np.ndarray:
    return np.asarray(atom.scene_coord, dtype=float)


def distance(atom1, atom2) -> float:
    return float(np.linalg.norm(xyz(atom1) - xyz(atom2)))


def _angle(a, b, c) -> float:
    """Angle a-b-c in radians."""
    u, v = xyz(a) - xyz(b), xyz(c) - xyz(b)
    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def atom_fields(prefix, atom, name_field="atom_name") -> dict[str, object]:
    """CSV fields describing one atom (all blank when ``atom`` is None)."""
    keys = [f"{prefix}_{f}" for f in [*ATOM_FIELDS, name_field, "element"]]
    if atom is None:
        return dict.fromkeys(keys, "")
    residue = atom.residue
    values = [getattr(atom, "serial_number", ""), display_chain_id(residue.chain_id),
              residue.name, residue.number, getattr(residue, "insertion_code", ""),
              atom.name, atom.element.name]
    return dict(zip(keys, values))


def write_csv(path: Path, columns: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_cif_table(input_path: Path, name: str, fields: list[str]) -> list:
    """Rows of one mmCIF table from the original input (``.gz`` allowed)."""
    if input_path.suffix.lower() == ".gz":
        with tempfile.TemporaryDirectory(prefix="cif_table_") as directory:
            unpacked = Path(directory) / "input.cif"
            with gzip.open(input_path, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target)
            return read_cif_table(unpacked, name, fields)
    rows = []
    for table in get_cif_tables(str(input_path), [name]):
        if table:
            rows.extend(table.fields(fields, allow_missing_fields=True))
    return rows


# ---------------------------------------------------------------------------
# Atoms and covalent bonds
# ---------------------------------------------------------------------------

def export_atoms(structures, output_path: Path) -> int:
    rows = []
    for structure in structures:
        for atom in structure.atoms:
            residue = atom.residue
            x, y, z = atom.scene_coord
            rows.append({
                "atom_id": f"{model_label(structure)}:{atom.serial_number}",
                "stable_atom_id": stable_atom_id(structure, atom),
                "model": model_label(structure),
                "serial": atom.serial_number,
                "chain": display_chain_id(residue.chain_id),
                "residue_name": residue.name,
                "residue_number": residue.number,
                "insertion_code": getattr(residue, "insertion_code", ""),
                "atom_name": atom.name,
                "element": atom.element.name,
                "alt_loc": str(getattr(atom, "alt_loc", "")).strip(),
                "occupancy": f"{float(atom.occupancy):.3f}",
                "x": f"{float(x):.4f}",
                "y": f"{float(y):.4f}",
                "z": f"{float(z):.4f}",
                "is_hydrogen": is_hydrogen(atom),
            })
    rows.sort(key=lambda row: (str(row["model"]), int(row["serial"])))
    write_csv(output_path, ATOM_COLUMNS, rows)
    return len(rows)


BOND_ORDERS = {"sing": "single", "doub": "double", "trip": "triple",
               "arom": "aromatic", "delo": "delocalized"}


def read_bond_definitions(input_path: Path) -> dict:
    """Bond orders from the input's _chem_comp_bond component templates."""
    definitions = {}
    for component, name1, name2, order, aromatic in read_cif_table(
        input_path, "chem_comp_bond",
        ["comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"],
    ):
        key = (component, frozenset((name1, name2)))
        annotation = (BOND_ORDERS.get(order.lower(), "unknown"),
                      {"Y": "yes", "N": "no"}.get(aromatic.upper(), "unknown"))
        # Conflicting template rows must not silently choose an order.
        if key in definitions and definitions[key] != annotation:
            annotation = ("unknown", "unknown")
        definitions[key] = annotation
    return definitions


def covalent_annotation(atom1, atom2, definitions) -> dict[str, str]:
    """Annotate existing connectivity; never infer bond order from distance."""
    order, aromatic, source = "unknown", "unknown", "unknown"
    key = (atom1.residue.name, frozenset((atom1.name, atom2.name)))
    if atom1.residue is atom2.residue and key in definitions:
        (order, aromatic), source = definitions[key], "input_chem_comp_bond"
    elif is_hydrogen(atom1) or is_hydrogen(atom2):
        # Covers added hydrogens whose names do not match the component template.
        order, aromatic, source = "single", "no", "hydrogen_single_bond_rule"
    return {"bond_order": order, "is_aromatic": aromatic, "annotation_source": source}


def _cif_value(value) -> str:
    """mmCIF '?' and '.' mean missing."""
    value = str(value).strip()
    return "" if value in {"?", "."} else value


def read_disulfide_records(input_path: Path) -> tuple[set[frozenset], int]:
    """Disulfides deposited in the input's _struct_conn table.

    Returns ``(pairs, symmetry_records)``: each pair is a frozenset of two
    atom keys (auth chain, auth residue number, insertion code, atom name).
    Disulfides to a symmetry mate are only counted: that partner is not in
    the model.
    """
    partner = ["auth_asym_id", "auth_seq_id", "PDB_ins_code", "label_atom_id", "symmetry"]
    fields = ["conn_type_id"] + [
        f"pdbx_ptnr{n}_{f}" if f == "PDB_ins_code" else f"ptnr{n}_{f}"
        for n in (1, 2) for f in partner
    ]
    pairs, symmetry_records = set(), 0
    for row in read_cif_table(input_path, "struct_conn", fields):
        if row[0].lower() != "disulf":
            continue
        if any(_cif_value(sym) not in {"", "1_555"} for sym in (row[5], row[10])):
            symmetry_records += 1
            continue
        pairs.add(frozenset((tuple(map(_cif_value, row[1:5])),
                             tuple(map(_cif_value, row[6:10])))))
    return pairs, symmetry_records


def disulfide_atom_key(atom) -> tuple[str, str, str, str]:
    residue = atom.residue
    return (str(residue.chain_id).strip(), str(residue.number), insertion_code(residue),
            atom.name)


def is_disulfide(atom1, atom2) -> bool:
    """A covalent bond between two sulfur atoms in different residues."""
    return (atom1.element.number == 16 and atom2.element.number == 16
            and atom1.residue is not atom2.residue)


def disulfide_summary(structure, records: set[frozenset]) -> dict[str, object]:
    """Disulfide bonds in the model, checked against the input's records."""
    def position(atom):
        return (display_chain_id(atom.residue.chain_id),
                residue_sort_value(atom.residue.number), disulfide_atom_key(atom))

    def label(atom):
        residue = atom.residue
        return (f"{display_chain_id(residue.chain_id)}:{residue.name}{residue.number}"
                f"{insertion_code(residue)}:{atom.name}")

    bonded = sorted((sorted(bond.atoms, key=position) for bond in structure.bonds
                     if is_disulfide(*bond.atoms)),
                    key=lambda pair: [position(atom) for atom in pair])
    bonded_keys = {frozenset(map(disulfide_atom_key, pair)) for pair in bonded}
    present = {disulfide_atom_key(atom) for atom in structure.atoms}
    return {
        "bonds": [" -- ".join(map(label, pair)) for pair in bonded],
        "in_input": len(bonded_keys & records),
        "not_in_input": len(bonded_keys - records),
        # Deposited disulfides whose two atoms are both in the model but unbonded.
        "input_not_bonded": sum(all(key in present for key in pair)
                                for pair in records - bonded_keys),
    }


def export_covalent_bonds(
    structures, output_path: Path, definitions, disulfides: set[frozenset] | None = None
) -> tuple[int, int]:
    """Write every covalent bond; return (bond count, bonds of unknown order)."""
    rows = []
    for structure in structures:
        for bond in structure.bonds:
            atom1, atom2 = bond.atoms
            row = {
                "bond_id": "--".join(sorted(stable_atom_id(structure, a) for a in bond.atoms)),
                "model": model_label(structure),
                **atom_fields("atom1", atom1, "name"),
                **atom_fields("atom2", atom2, "name"),
                **covalent_annotation(atom1, atom2, definitions),
                "bond_length_A": f"{distance(atom1, atom2):.4f}",
                "same_residue": atom1.residue is atom2.residue,
                "contains_hydrogen": is_hydrogen(atom1) or is_hydrogen(atom2),
                "is_disulfide": "no",
                "disulfide_in_input": "",
            }
            if is_disulfide(atom1, atom2):
                row["is_disulfide"] = "yes"
                if disulfides is not None:
                    key = frozenset(map(disulfide_atom_key, (atom1, atom2)))
                    row["disulfide_in_input"] = "yes" if key in disulfides else "no"
                if row["bond_order"] == "unknown":
                    row.update(bond_order="single", is_aromatic="no",
                               annotation_source="disulfide_single_bond_rule")
            rows.append(row)

    rows.sort(key=lambda row: (
        str(row["model"]),
        str(row["atom1_chain"]), residue_sort_value(row["atom1_residue_number"]),
        str(row["atom1_name"]),
        str(row["atom2_chain"]), residue_sort_value(row["atom2_residue_number"]),
        str(row["atom2_name"]),
    ))
    write_csv(output_path, COVALENT_COLUMNS, rows)
    return len(rows), sum(row["bond_order"] == "unknown" for row in rows)


# ---------------------------------------------------------------------------
# Hydrogen bonds: Mayo energy filter
#
# Energy function from Dahiyat, Gordon & Mayo (1997) Protein Sci 6:1333-1337,
# implemented as in KGS's kgs_prepare.py (ExcitedStates/KGS), including its
# geometric limits, acceptor-base choice, plane normals, and default cutoff.
# ---------------------------------------------------------------------------

MAYO_D0_KCAL = 8.0  # well depth, kcal/mol
MAYO_R0_A = 2.8  # equilibrium donor-acceptor distance, Angstrom
MAYO_PSI0 = np.radians(109.5)  # ideal H-A-base angle for sp3 acceptors
# H-bonds with energy below this are retained (KGS / Kinematic Flexibility
# Analysis default; KINARI leaves the cutoff to the user).
MAYO_ENERGY_CUTOFF_KCAL = -1.0

# Hybridization from ChimeraX IDATM atom types (same table as KGS).
SP3_IDATM = {"C3", "N3+", "N3", "O3", "S3+", "S3", "P3+"}
SP2_IDATM = {"C2", "Car", "Cac", "N2+", "N2", "Npl", "Ng+", "Ntr", "O2", "O3-", "O2-", "S2"}


def hybridization(atom) -> int | None:
    """3 for sp3, 2 for sp2, None for anything else (e.g. sp1 or unknown)."""
    idatm = getattr(atom, "idatm_type", "")
    return 3 if idatm in SP3_IDATM else 2 if idatm in SP2_IDATM else None


def _ordered_neighbors(atom) -> list:
    """Covalent neighbors in file order (heavy atoms first), for determinism."""
    return sorted(atom.neighbors, key=lambda a: (is_hydrogen(a), a.serial_number))


def acceptor_base(acceptor):
    """The atom covalently bonded to the acceptor (first heavy-atom neighbor)."""
    neighbors = _ordered_neighbors(acceptor)
    return neighbors[0] if neighbors else None


def _unit_normal(origin, a, b) -> np.ndarray:
    normal = np.cross(a - origin, b - origin)
    return normal / np.linalg.norm(normal)


def _sp2_plane_normal(center, fallback_a=None, fallback_b=None) -> np.ndarray | None:
    """Normal of the plane of an sp2 center's covalent neighbors (KGS rule)."""
    n = [xyz(a) for a in _ordered_neighbors(center)]
    if len(n) >= 3:
        return _unit_normal(n[0], n[1], n[2])
    if len(n) == 2:
        return _unit_normal(xyz(center), n[1], n[0])
    if fallback_a is not None:
        return _unit_normal(xyz(fallback_a), xyz(center), xyz(fallback_b))
    return None


def mayo_energy(donor, hydrogen, acceptor) -> tuple[float | None, str]:
    """Mayo H-bond energy in kcal/mol, or ``(None, reason)`` if undefined.

    E = D0 [5 (R0/R)^12 - 6 (R0/R)^10] F, with R the donor-acceptor distance
    and F the hybridization-dependent angular term:
      sp3 donor, sp3 acceptor: cos^2(theta) cos^2(psi - 109.5)
      sp3 donor, sp2 acceptor: cos^2(theta) cos^2(psi)
      sp2 donor, sp3 acceptor: cos^4(theta)
      sp2 donor, sp2 acceptor: cos^2(theta) cos^2(max(phi, psi))
    theta = D-H-A angle, psi = H-A-base angle, phi = angle between the
    normals of the donor and acceptor-base sp2 planes (supplement if < 90).
    """
    if hydrogen is None:
        return None, "no explicit donor hydrogen"
    base = acceptor_base(acceptor)
    if base is None:
        return None, "acceptor has no bonded base atom"
    donor_sp, acceptor_sp = hybridization(donor), hybridization(acceptor)
    if donor_sp is None or acceptor_sp is None:
        return None, (
            f"unsupported hybridization (donor {getattr(donor, 'idatm_type', '?')}, "
            f"acceptor {getattr(acceptor, 'idatm_type', '?')})"
        )

    r = distance(donor, acceptor)
    theta = _angle(donor, hydrogen, acceptor)
    psi = _angle(hydrogen, acceptor, base)
    # Geometric limits of the function (as in KGS).
    if r < 2.5 or r > 3.9:
        return None, f"outside Mayo geometry (D..A {r:.2f} A not in 2.5-3.9)"
    if theta < np.pi / 2:
        return None, "outside Mayo geometry (D-H..A angle < 90 deg)"
    if donor_sp == 3 and acceptor_sp == 3 and psi - MAYO_PSI0 > np.pi / 2:
        return None, "outside Mayo geometry (H..A-base angle)"
    if donor_sp == 3 and acceptor_sp == 2 and psi < np.pi / 2:
        return None, "outside Mayo geometry (H..A-base angle < 90 deg)"

    ratio = MAYO_R0_A / r
    distance_term = MAYO_D0_KCAL * (5 * ratio**12 - 6 * ratio**10)
    cos2_theta = np.cos(theta) ** 2
    if (donor_sp, acceptor_sp) == (3, 3):
        angular = cos2_theta * np.cos(psi - MAYO_PSI0) ** 2
    elif (donor_sp, acceptor_sp) == (3, 2):
        angular = cos2_theta * np.cos(psi) ** 2
    elif (donor_sp, acceptor_sp) == (2, 3):
        angular = cos2_theta**2
    else:
        donor_normal = _sp2_plane_normal(donor)
        if donor_normal is None:
            return None, "sp2 donor plane undefined (fewer than 2 neighbors)"
        base_normal = _sp2_plane_normal(base, acceptor, hydrogen)
        phi = float(np.arccos(np.clip(np.dot(donor_normal, base_normal), -1.0, 1.0)))
        phi = max(phi, np.pi - phi)  # supplement if < 90 degrees
        angular = cos2_theta * np.cos(max(phi, psi)) ** 2
    return float(distance_term * angular), ""


def structure_counts(structure) -> dict[str, int]:
    return {"atoms": len(structure.atoms), "covalent_bonds": len(structure.bonds),
            "residues": len(structure.residues)}


def filter_hbonds_by_mayo_energy(
    session,
    structure,
    *,
    relaxed_criteria: bool,
    include_intraresidue: bool,
    cutoff: float = MAYO_ENERGY_CUTOFF_KCAL,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Score every ChimeraX H-bond with the Mayo energy and delete the
    pseudobonds of those not below ``cutoff``.

    Only pseudobonds are deleted; atoms, covalent bonds, and residues are
    checked to be unchanged. Returns ``(rows for the CSV, summary counts)``.
    """
    slop = {"dist_slop": rec_dist_slop, "angle_slop": rec_angle_slop} if relaxed_criteria \
        else {"dist_slop": 0.0, "angle_slop": 0.0}
    pairs = find_hbonds(session, [structure], inter_model=False, intra_model=True,
                        inter_submodel=False, status=True, **slop)
    if not include_intraresidue:
        pairs = [(d, a) for d, a in pairs if d.residue is not a.residue]

    # ChimeraX H-bond pseudobonds, keyed by their sorted endpoint atom IDs.
    # ChimeraX draws them from the donor hydrogen when there is one.
    def pair_key(atom1, atom2):
        return tuple(sorted((stable_atom_id(structure, atom1), stable_atom_id(structure, atom2))))

    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    pseudobonds = list(group.pseudobonds) if group is not None else []
    index: dict[tuple, list] = {}
    for pseudobond in pseudobonds:
        index.setdefault(pair_key(*pseudobond.atoms), []).append(pseudobond)

    rows, candidate_keys, retained_keys = [], set(), set()
    for donor, acceptor in pairs:
        hydrogens = [n for n in _ordered_neighbors(donor) if is_hydrogen(n)]
        drawn = [h for h in hydrogens if pair_key(h, acceptor) in index]
        hydrogen = drawn[0] if drawn else min(
            hydrogens, key=lambda h: distance(h, acceptor), default=None)
        energy, note = mayo_energy(donor, hydrogen, acceptor)
        retained = energy is not None and energy < cutoff
        key = next((pair_key(end, acceptor) for end in (hydrogen, donor)
                    if end is not None and pair_key(end, acceptor) in index), None)
        if key is not None:
            candidate_keys.add(key)
            if retained:
                retained_keys.add(key)

        base = acceptor_base(acceptor)
        donor_sp, acceptor_sp = hybridization(donor), hybridization(acceptor)
        rows.append({
            "model": model_label(structure),
            **atom_fields("donor", donor),
            **atom_fields("hydrogen", hydrogen),
            **atom_fields("acceptor", acceptor),
            "donor_acceptor_distance_A": f"{distance(donor, acceptor):.4f}",
            "hydrogen_acceptor_distance_A":
                f"{distance(hydrogen, acceptor):.4f}" if hydrogen is not None else "",
            "donor_hydrogen_acceptor_angle_deg": (
                f"{np.degrees(_angle(donor, hydrogen, acceptor)):.2f}"
                if hydrogen is not None else ""),
            "same_residue": donor.residue is acceptor.residue,
            "same_chain": donor.residue.chain_id == acceptor.residue.chain_id,
            "involves_water": (donor.residue.name in WATER_NAMES
                               or acceptor.residue.name in WATER_NAMES),
            "criteria": "relaxed" if relaxed_criteria else "strict",
            "donor_hybridization": f"sp{donor_sp}" if donor_sp else "",
            "acceptor_hybridization": f"sp{acceptor_sp}" if acceptor_sp else "",
            "acceptor_base_atom": base.name if base is not None else "",
            "mayo_energy_kcal_mol": f"{energy:.4f}" if energy is not None else "",
            "retained": retained,
            "energy_note": note,
        })

    # A pseudobond is deleted only if no candidate using it is retained.
    to_delete = [pb for key in sorted(candidate_keys - retained_keys) for pb in index[key]]
    before = structure_counts(structure)
    for pseudobond in to_delete:
        # PseudobondGroup has delete_pseudobond (singular) in ChimeraX 1.12.
        group.delete_pseudobond(pseudobond)
    after = structure_counts(structure)
    if before != after:
        raise RuntimeError(
            f"Removing H-bond pseudobonds changed the structure: {before} -> {after}"
        )

    rows.sort(key=lambda row: (
        str(row["model"]),
        str(row["donor_chain"]), residue_sort_value(row["donor_residue_number"]),
        str(row["donor_atom_name"]),
        str(row["acceptor_chain"]), residue_sort_value(row["acceptor_residue_number"]),
        str(row["acceptor_atom_name"]),
    ))
    computed = [row for row in rows if row["mayo_energy_kcal_mol"]]
    summary = {
        "cutoff_kcal_mol": cutoff,
        "candidates": len(rows),
        "retained": sum(bool(row["retained"]) for row in rows),
        "excluded_by_energy": sum(not row["retained"] for row in computed),
        "energy_not_computed": len(rows) - len(computed),
        "pseudobonds_before": len(pseudobonds),
        "pseudobonds_removed": len(to_delete),
        "pseudobonds_after": len(pseudobonds) - len(to_delete),
        "pseudobonds_without_candidate": len(set(index) - candidate_keys),
    }
    return rows, summary


# ---------------------------------------------------------------------------
# Inspection (chains, components, warnings shown before curation)
# ---------------------------------------------------------------------------

def chain_class(polymer_types: set[int]) -> str:
    if polymer_types == {Residue.PT_AMINO}:
        return "protein"
    if polymer_types == {Residue.PT_NUCLEIC}:
        return "nucleic acid"
    return "mixed polymer" if polymer_types else "non-polymer"


def component_class(residue) -> str:
    categories = {atom.structure_category for atom in residue.atoms}
    if "ions" in categories:
        return "ion"
    return "ligand" if "ligand" in categories else "non-polymer"


def _preview(items: list[str]) -> str:
    return ", ".join(items[:8]) + (" ..." if len(items) > 8 else "")


def inspect_atomic_structure(structure: AtomicStructure) -> dict[str, object]:
    residues = list(structure.residues)
    polymer = [r for r in residues if r.polymer_type != Residue.PT_NONE]
    waters = [r for r in residues if r.polymer_type == Residue.PT_NONE and is_water(r)]
    others = [r for r in residues if r.polymer_type == Residue.PT_NONE and not is_water(r)]

    descriptions = {display_chain_id(chain.chain_id): str(getattr(chain, "description", "") or "")
                    for chain in structure.chains}
    chains = []
    for chain_id in sorted({display_chain_id(r.chain_id) for r in residues}):
        def in_chain(group):
            return [r for r in group if display_chain_id(r.chain_id) == chain_id]
        chain_polymer = in_chain(polymer)
        chains.append({
            "chain_id": chain_id,
            "class": chain_class({r.polymer_type for r in chain_polymer}),
            "polymer_residues": len(chain_polymer),
            "nonpolymer_residues": len(in_chain(others)),
            "water_residues": len(in_chain(waters)),
            "atoms": sum(len(r.atoms) for r in in_chain(residues)),
            "description": descriptions.get(chain_id, ""),
        })

    components = sorted(
        ({"id": residue_id(r), "chain_id": display_chain_id(r.chain_id),
          "residue_name": r.name, "residue_number": r.number,
          "insertion_code": insertion_code(r), "class": component_class(r),
          "atoms": len(r.atoms)} for r in others),
        key=lambda item: (str(item["chain_id"]), residue_sort_value(item["residue_number"]),
                          str(item["residue_name"])),
    )

    warnings = []
    alternates = sorted({residue_id(atom.residue) for atom in structure.atoms
                         if getattr(atom, "num_alt_locs", 0) > 1})
    if alternates:
        warnings.append(f"Alternate locations occur in {len(alternates)} residue(s): "
                        f"{_preview(alternates)}")
    missing_heavy = []
    for residue in polymer:
        try:
            if residue.is_missing_heavy_template_atoms():
                missing_heavy.append(residue_id(residue))
        except RuntimeError:
            pass
    if missing_heavy:
        warnings.append(f"Missing heavy atoms detected in {len(missing_heavy)} residue(s): "
                        f"{_preview(missing_heavy)}")
    for chain in structure.chains:
        missing_count = max(0, chain.num_residues - chain.num_existing_residues)
        if missing_count:
            warnings.append(f"Chain {display_chain_id(chain.chain_id)} has "
                            f"{missing_count} unresolved residue position(s).")
    if len(structure.bonds) == 0:
        warnings.append("No covalent bonds were found or inferred on import.")
    if getattr(structure, "num_coordsets", 1) > 1:
        warnings.append(f"The model contains {structure.num_coordsets} coordinate sets; "
                        "the active coordinate set will be used for tabular exports.")

    return {
        "model_id": model_label(structure),
        "name": structure.name,
        "atoms": len(structure.atoms),
        "residues": len(residues),
        "covalent_bonds": len(structure.bonds),
        "chains": chains,
        "components": components,
        "waters": {"residues": len(waters), "atoms": sum(len(r.atoms) for r in waters)},
        "warnings": warnings,
    }


def inspection_manifest(input_path: Path, structures) -> dict[str, object]:
    models = [inspect_atomic_structure(structure) for structure in structures]
    if len(models) > 1:
        for model in models:
            model["warnings"].insert(
                0, f"The file contains {len(models)} atomic models; select one explicitly.")
    return {"schema_version": 1, "input_path": str(input_path), "models": models}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _title(name: str) -> str:
    return name.replace("_", " ").capitalize()


def format_curation_report(report: dict[str, object]) -> str:
    """Render the exported audit information as a readable text report."""
    removed = report["removed"]
    lines = [
        "Protein curation report",
        "=======================",
        "",
        f"Input: {report.get('input_source') or report['input_path']}",
        f"Selected model: {report['selected_model']} (ChimeraX #{report['selected_model_id']})",
        "Selected chains: " + ", ".join(report["selected_chains"]),
        "Kept components: " + (", ".join(report["kept_components"]) or "none"),
        f"Solvent handling: {str(report['solvent_handling']).replace('_', ' ')}",
        f"Protonation: {report['protonation']}",
        f"Hydrogen-bond criteria: {report['hbond_criteria']}",
        "Include intra-residue hydrogen bonds: "
        + ("yes" if report["include_intraresidue_hbonds"] else "no"),
        "",
        "Warnings",
        "--------",
        *([f"- {warning}" for warning in report["warnings"]] or ["- none"]),
        "",
        "Removed",
        "-------",
        f"- Polymer residues: {removed.get('polymer_residues', 0)}",
        "- Components: " + (", ".join(removed.get("components", [])) or "none"),
        f"- Solvent residues: {removed.get('solvent_residues', 0)}",
        f"- Solvent atoms: {removed.get('solvent_atoms', 0)}",
        "",
        "Counts",
        "------",
        *[f"- {_title(name)}: {value}" for name, value in report["counts"].items()],
    ]

    disulfides = report.get("disulfides")
    if disulfides is not None:
        lines += [
            "", "Disulfide bonds", "---------------",
            f"- In model: {len(disulfides['bonds'])} "
            f"({disulfides['in_input']} listed in input _struct_conn, "
            f"{disulfides['not_in_input']} not listed)",
            *[f"  - {pair}" for pair in disulfides["bonds"]],
        ]
        if disulfides["input_not_bonded"]:
            lines.append("- Listed in input but not bonded in model: "
                         f"{disulfides['input_not_bonded']}")
        if disulfides["symmetry_records"]:
            lines.append("- Input disulfides to a symmetry mate (not in model): "
                         f"{disulfides['symmetry_records']}")

    energy = report.get("hbond_energy_filter")
    if energy:
        lines += [
            "", "Hydrogen-bond energy filter", "---------------------------",
            "- Function: Mayo (Dahiyat, Gordon & Mayo 1997), as implemented in KGS",
            f"- Rule: retain if energy < {energy['cutoff_kcal_mol']} kcal/mol",
            f"- Candidates: {energy['candidates']}",
            f"- Retained: {energy['retained']}",
            f"- Excluded by energy: {energy['excluded_by_energy']}",
            f"- Excluded, energy not computed: {energy['energy_not_computed']}",
            f"- ChimeraX H-bond pseudobonds: {energy['pseudobonds_before']} found, "
            f"{energy['pseudobonds_removed']} removed, "
            f"{energy['pseudobonds_after']} in saved session",
        ]

    lines += ["", "Output files", "------------",
              *[f"- {_title(name)}: {value}" for name, value in report["outputs"].items()], ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Curation job
# ---------------------------------------------------------------------------

def curate_model(structure: AtomicStructure, job: dict) -> dict[str, object]:
    """Delete unselected polymer chains and components (solvent is handled later)."""
    selected_chains = set(job["selected_chains"])
    kept_components = set(job["kept_components"])
    removed = {"polymer_residues": 0, "components": [], "solvent_residues": 0,
               "solvent_atoms": 0}
    to_remove = []
    for residue in list(structure.residues):
        if residue.polymer_type != Residue.PT_NONE:
            if display_chain_id(residue.chain_id) not in selected_chains:
                removed["polymer_residues"] += 1
                to_remove.append(residue)
        elif not is_water(residue) and residue_id(residue) not in kept_components:
            removed["components"].append(residue_id(residue))
            to_remove.append(residue)
    for residue in to_remove:
        structure.delete_residue(residue)
    if len(structure.atoms) == 0:
        raise RuntimeError("Curation removed every atom from the selected model.")
    return removed


def main(session) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    job = json.loads(parser.parse_args().job.read_text(encoding="utf-8"))
    input_path = Path(job["input_path"])
    run(session, f"open {command_path(input_path)}")
    structures = session.models.list(type=AtomicStructure)
    if not structures:
        raise RuntimeError(f"No atomic structure was read from {input_path}")

    action = job.get("action", "curate")
    if action == "inspect":
        output_path = Path(job["inspection_output"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(inspection_manifest(input_path, structures), indent=2),
                               encoding="utf-8")
        session.logger.info(f"Wrote structure inspection to {output_path}")
        return
    if action != "curate":
        raise RuntimeError(f"Unsupported worker action: {action}")

    model_number = int(job["model_number"])
    if not 1 <= model_number <= len(structures):
        raise RuntimeError(
            f"Model {model_number} is unavailable; found {len(structures)} model(s).")
    structure = structures[model_number - 1]
    others = [item for item in structures if item is not structure]
    if others:
        session.models.close(others)
    model = model_label(structure)
    outputs = {key: Path(job[f"{key}_output"])
               for key in ("structure", "session", "atom", "covalent", "hydrogen", "report")}

    # Remove unselected material, then (optionally) all solvent.
    before_atoms, before_residues = len(structure.atoms), len(structure.residues)
    removed = curate_model(structure, job)
    if job.get("delete_solvent", False):
        atoms, residues = len(structure.atoms), len(structure.residues)
        run(session, "delete solvent")
        removed["solvent_residues"] = residues - len(structure.residues)
        removed["solvent_atoms"] = atoms - len(structure.atoms)
    atoms_before_hydrogenation = len(structure.atoms)

    # Add hydrogens, find H-bonds, keep only those below the Mayo energy cutoff.
    run(session, f"addh #{model}")
    relax = "true" if job["relaxed_hbonds"] else "false"
    intra = "true" if job["include_intraresidue"] else "false"
    run(session, f"hbonds #{model} interModel false interSubmodel false relax {relax} "
                 f"intraRes {intra} makePseudobonds true")
    hbond_rows, energy_filter = filter_hbonds_by_mayo_energy(
        session, structure, relaxed_criteria=bool(job["relaxed_hbonds"]),
        include_intraresidue=bool(job["include_intraresidue"]),
        cutoff=float(job.get("hbond_energy_cutoff", MAYO_ENERGY_CUTOFF_KCAL)))

    run(session, f"hide #{model} cartoons")
    run(session, f"show #{model} atoms")
    outputs["structure"].parent.mkdir(parents=True, exist_ok=True)
    run(session, f"save {command_path(outputs['structure'])} format mmcif")
    run(session, f"save {command_path(outputs['session'])}")

    # Tables.
    atom_count = export_atoms([structure], outputs["atom"])
    disulfide_records, symmetry_disulfides = read_disulfide_records(input_path)
    covalent_count, unknown_orders = export_covalent_bonds(
        [structure], outputs["covalent"], read_bond_definitions(input_path), disulfide_records)
    disulfides = {**disulfide_summary(structure, disulfide_records),
                  "symmetry_records": symmetry_disulfides}
    write_csv(outputs["hydrogen"], HYDROGEN_COLUMNS, hbond_rows)
    without_hydrogen = sum(not row["hydrogen_atom_name"] for row in hbond_rows)

    # Warnings: inspection warnings for this model, then anything found here.
    inspected = job.get("inspection", {}).get("models", [])
    warnings = list(inspected[model_number - 1].get("warnings", [])
                    if model_number <= len(inspected) else [])
    new_warnings = [
        (unknown_orders,
         f"{unknown_orders} covalent bond(s) have unknown bond order. Annotations use input "
         "component templates and a single-bond rule for hydrogens; inter-residue bonds and "
         "unmatched heavy-atom bonds remain unknown."),
        (disulfides["input_not_bonded"],
         f"{disulfides['input_not_bonded']} disulfide(s) listed in the input's _struct_conn "
         "are not bonded in the model."),
        (disulfides["not_in_input"],
         f"{disulfides['not_in_input']} S-S bond(s) in the model are not listed as disulfides "
         "in the input's _struct_conn (disulfide_in_input = no)."),
        (energy_filter["energy_not_computed"],
         f"{energy_filter['energy_not_computed']} H-bond(s) have no Mayo energy (see "
         "energy_note in the H-bond CSV) and were not retained."),
        (energy_filter["pseudobonds_without_candidate"],
         f"{energy_filter['pseudobonds_without_candidate']} ChimeraX H-bond pseudobond(s) "
         "had no matching candidate and were left unfiltered."),
    ]
    for count, warning in new_warnings:
        if count:
            warnings.append(warning)
            session.logger.warning(warning)

    report = {
        "schema_version": 1,
        "input_path": str(input_path),
        "input_source": job.get("input_source", str(input_path)),
        "selected_model": model_number,
        "selected_model_id": model,
        "selected_chains": job["selected_chains"],
        "kept_components": job["kept_components"],
        "solvent_handling": "delete_all" if job.get("delete_solvent", False) else "keep_all",
        "protonation": job.get("protonation", "ChimeraX addh defaults"),
        "hbond_criteria": "relaxed" if job["relaxed_hbonds"] else "strict",
        "include_intraresidue_hbonds": bool(job["include_intraresidue"]),
        "warnings": warnings,
        "removed": removed,
        "hbond_energy_filter": energy_filter,
        "disulfides": disulfides,
        "counts": {
            "input_atoms": before_atoms,
            "input_residues": before_residues,
            "atoms_before_hydrogenation": atoms_before_hydrogenation,
            "exported_atoms": atom_count,
            "exported_covalent_bonds": covalent_count,
            "covalent_bonds_with_unknown_order": unknown_orders,
            "disulfide_bonds": len(disulfides["bonds"]),
            "exported_hydrogen_bonds": len(hbond_rows),
            "retained_hydrogen_bonds": energy_filter["retained"],
            "chimerax_hbond_pseudobonds": energy_filter["pseudobonds_after"],
            "hydrogen_bonds_without_explicit_hydrogen": without_hydrogen,
        },
        "outputs": job.get("final_outputs", {
            name: str(outputs[key]) for name, key in [
                ("cleaned_structure", "structure"), ("chimerax_session", "session"),
                ("atoms", "atom"), ("covalent_bonds", "covalent"),
                ("hydrogen_bonds", "hydrogen"), ("curation_report", "report")]
        }),
    }
    outputs["report"].parent.mkdir(parents=True, exist_ok=True)
    outputs["report"].write_text(format_curation_report(report), encoding="utf-8")
    session.logger.info(
        f"Pipeline complete for {input_path}: {atom_count} atoms, {covalent_count} covalent "
        f"bonds, {len(hbond_rows)} hydrogen bonds ({energy_filter['retained']} retained by "
        f"Mayo energy < {energy_filter['cutoff_kcal_mol']} kcal/mol), {without_hydrogen} "
        "without an explicit donor hydrogen."
    )


if "session" in globals():
    main(session)
