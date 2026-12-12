"""ChimeraX pipeline worker script"""

#add comments

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import tempfile
from math import acos, degrees, sqrt
from pathlib import Path

import numpy as np

from chimerax.atomic import AtomicStructure, Residue
from chimerax.core.commands import run
from chimerax.hbonds import find_hbonds, rec_angle_slop, rec_dist_slop
from chimerax.mmcif import get_cif_tables


WATER_NAMES = {"HOH", "WAT", "DOD"}

ATOM_COLUMNS = [
    "atom_id",
    "stable_atom_id",
    "model",
    "serial",
    "chain",
    "residue_name",
    "residue_number",
    "insertion_code",
    "atom_name",
    "element",
    "alt_loc",
    "occupancy",
    "x",
    "y",
    "z",
    "is_hydrogen",
]

COVALENT_COLUMNS = [
    "bond_id",
    "model",
    "atom1_serial",
    "atom1_chain",
    "atom1_residue_name",
    "atom1_residue_number",
    "atom1_insertion_code",
    "atom1_name",
    "atom1_element",
    "atom2_serial",
    "atom2_chain",
    "atom2_residue_name",
    "atom2_residue_number",
    "atom2_insertion_code",
    "atom2_name",
    "atom2_element",
    "bond_length_A",
    "same_residue",
    "contains_hydrogen",
    "bond_order",
    "is_aromatic",
    "annotation_source",
    "is_disulfide",
    "disulfide_in_input",
]

HYDROGEN_COLUMNS = [
    "model",
    "donor_serial",
    "donor_chain",
    "donor_residue_name",
    "donor_residue_number",
    "donor_insertion_code",
    "donor_atom_name",
    "donor_element",
    "hydrogen_serial",
    "hydrogen_chain",
    "hydrogen_residue_name",
    "hydrogen_residue_number",
    "hydrogen_insertion_code",
    "hydrogen_atom_name",
    "hydrogen_element",
    "acceptor_serial",
    "acceptor_chain",
    "acceptor_residue_name",
    "acceptor_residue_number",
    "acceptor_insertion_code",
    "acceptor_atom_name",
    "acceptor_element",
    "donor_acceptor_distance_A",
    "hydrogen_acceptor_distance_A",
    "donor_hydrogen_acceptor_angle_deg",
    "same_residue",
    "same_chain",
    "involves_water",
    "criteria",
    "donor_hybridization",
    "acceptor_hybridization",
    "acceptor_base_atom",
    "mayo_energy_kcal_mol",
    "retained",
    "energy_note",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    return parser.parse_args()


def command_path(path: Path) -> str:
    """Quote a filesystem path for use in a ChimeraX text command."""
    return json.dumps(str(path))


def model_label(structure: AtomicStructure) -> str:
    return ".".join(str(part) for part in structure.id)


def atom_id(structure: AtomicStructure, atom) -> str:
    return f"{model_label(structure)}:{atom.serial_number}"


def display_chain_id(chain_id: str) -> str:
    """Give blank chain IDs a selectable, printable representation."""
    return chain_id.strip() or "_"


def residue_id(residue) -> str:
    insertion_code = str(getattr(residue, "insertion_code", "")).strip()
    position = f"{residue.number}{insertion_code}"
    return f"{display_chain_id(residue.chain_id)}:{position}:{residue.name}"


def stable_atom_id(structure: AtomicStructure, atom) -> str:
    residue = atom.residue
    alt_loc = str(getattr(atom, "alt_loc", "")).strip() or "."
    return ":".join(
        [
            model_label(structure),
            residue_id(residue),
            atom.name,
            alt_loc,
        ]
    )


def is_water(residue) -> bool:
    categories = {atom.structure_category for atom in residue.atoms}
    return residue.name in Residue.water_res_names or "solvent" in categories


def component_class(residue) -> str:
    categories = {atom.structure_category for atom in residue.atoms}
    if "ions" in categories:
        return "ion"
    if "ligand" in categories:
        return "ligand"
    return "non-polymer"


def distance(coord1, coord2) -> float:
    return float(np.linalg.norm(np.asarray(coord1) - np.asarray(coord2)))


def residue_sort_value(value):
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def atom_fields(prefix, atom) -> dict[str, object]:
    if atom is None:
        return {
            f"{prefix}_serial": "",
            f"{prefix}_chain": "",
            f"{prefix}_residue_name": "",
            f"{prefix}_residue_number": "",
            f"{prefix}_insertion_code": "",
            f"{prefix}_atom_name": "",
            f"{prefix}_element": "",
        }

    residue = atom.residue
    return {
        f"{prefix}_serial": getattr(atom, "serial_number", ""),
        f"{prefix}_chain": display_chain_id(residue.chain_id),
        f"{prefix}_residue_name": residue.name,
        f"{prefix}_residue_number": residue.number,
        f"{prefix}_insertion_code": getattr(residue, "insertion_code", ""),
        f"{prefix}_atom_name": atom.name,
        f"{prefix}_element": atom.element.name,
    }


def covalent_atom_fields(prefix, atom) -> dict[str, object]:
    residue = atom.residue
    return {
        f"{prefix}_serial": getattr(atom, "serial_number", ""),
        f"{prefix}_chain": display_chain_id(residue.chain_id),
        f"{prefix}_residue_name": residue.name,
        f"{prefix}_residue_number": residue.number,
        f"{prefix}_insertion_code": getattr(residue, "insertion_code", ""),
        f"{prefix}_name": atom.name,
        f"{prefix}_element": atom.element.name,
    }


def donor_hydrogen(donor, acceptor):
    hydrogens = [
        neighbor for neighbor in donor.neighbors if neighbor.element.number == 1
    ]
    if not hydrogens:
        return None
    return min(
        hydrogens,
        key=lambda hydrogen: distance(hydrogen.scene_coord, acceptor.scene_coord),
    )


def dha_angle(donor, hydrogen, acceptor):
    if hydrogen is None:
        return None

    h_coord = np.asarray(hydrogen.scene_coord, dtype=float)
    dh = np.asarray(donor.scene_coord, dtype=float) - h_coord
    ha = np.asarray(acceptor.scene_coord, dtype=float) - h_coord
    denominator = np.linalg.norm(dh) * np.linalg.norm(ha)
    if denominator == 0:
        return None

    cosine = float(np.dot(dh, ha) / denominator)
    cosine = max(-1.0, min(1.0, cosine))
    return degrees(acos(cosine))


def export_atoms(structures, output_path: Path) -> int:
    rows: list[dict[str, object]] = []
    for structure in structures:
        for atom in structure.atoms:
            residue = atom.residue
            x, y, z = atom.scene_coord
            rows.append(
                {
                    "atom_id": atom_id(structure, atom),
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
                    "is_hydrogen": atom.element.number == 1,
                }
            )

    rows.sort(key=lambda row: (str(row["model"]), int(row["serial"])))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ATOM_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def read_bond_definitions(input_path: Path) -> dict:
    """Read component templates from the original input, before ChimeraX saves it."""
    if input_path.suffix.lower() == ".gz":
        with tempfile.TemporaryDirectory(prefix="bond_definitions_") as directory:
            unpacked = Path(directory) / "input.cif"
            with gzip.open(input_path, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target)
            return read_bond_definitions(unpacked)

    tables = get_cif_tables(str(input_path), ["chem_comp_bond"])
    definitions = {}
    for table in tables:
        if not table:
            continue
        for component, name1, name2, order, aromatic in table.fields(
            ["comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"],
            allow_missing_fields=True,
        ):
            key = (component, frozenset((name1, name2)))
            annotation = (
                {"sing": "single", "doub": "double", "trip": "triple",
                 "arom": "aromatic", "delo": "delocalized"}.get(order.lower(), "unknown"),
                {"Y": "yes", "N": "no"}.get(aromatic.upper(), "unknown"),
            )
            # Conflicting template rows must not silently choose an order.
            if key in definitions and definitions[key] != annotation:
                annotation = ("unknown", "unknown")
            definitions[key] = annotation
    return definitions


def covalent_annotation(atom1, atom2, definitions) -> dict[str, str]:
    """Annotate existing connectivity; never infer bond order from distance."""
    order, aromatic, source = "unknown", "unknown", "unknown"
    if atom1.residue is atom2.residue:
        key = (atom1.residue.name, frozenset((atom1.name, atom2.name)))
        if key in definitions:
            order, aromatic = definitions[key]
            source = "input_chem_comp_bond"
    # Covers added hydrogens whose names do not match the component template.
    if source == "unknown" and (
        atom1.element.number == 1 or atom2.element.number == 1
    ):
        order, aromatic, source = "single", "no", "hydrogen_single_bond_rule"
    return {
        "bond_order": order,
        "is_aromatic": aromatic,
        "annotation_source": source,
    }


def _cif_value(value) -> str:
    """mmCIF '?' and '.' mean missing."""
    value = str(value).strip()
    return "" if value in {"?", "."} else value


def read_disulfide_records(input_path: Path) -> tuple[set[frozenset], int]:
    """Disulfides deposited in the input's _struct_conn table.

    Returns ``(pairs, symmetry_records)``: each pair is a frozenset of two
    atom keys (auth chain, auth residue number, insertion code, atom name).
    Disulfides to a symmetry mate are counted but not returned, because their
    partner atom is not in the model.
    """
    if input_path.suffix.lower() == ".gz":
        with tempfile.TemporaryDirectory(prefix="disulfides_") as directory:
            unpacked = Path(directory) / "input.cif"
            with gzip.open(input_path, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target)
            return read_disulfide_records(unpacked)

    pairs: set[frozenset] = set()
    symmetry_records = 0
    for table in get_cif_tables(str(input_path), ["struct_conn"]):
        if not table:
            continue
        for row in table.fields(
            [
                "conn_type_id",
                "ptnr1_auth_asym_id", "ptnr1_auth_seq_id", "pdbx_ptnr1_PDB_ins_code",
                "ptnr1_label_atom_id", "ptnr1_symmetry",
                "ptnr2_auth_asym_id", "ptnr2_auth_seq_id", "pdbx_ptnr2_PDB_ins_code",
                "ptnr2_label_atom_id", "ptnr2_symmetry",
            ],
            allow_missing_fields=True,
        ):
            if row[0].lower() != "disulf":
                continue
            if any(_cif_value(sym) not in {"", "1_555"} for sym in (row[5], row[10])):
                symmetry_records += 1
                continue
            pairs.add(frozenset((
                tuple(_cif_value(v) for v in row[1:5]),
                tuple(_cif_value(v) for v in row[6:10]),
            )))
    return pairs, symmetry_records


def disulfide_atom_key(atom) -> tuple[str, str, str, str]:
    residue = atom.residue
    return (
        str(residue.chain_id).strip(),
        str(residue.number),
        str(getattr(residue, "insertion_code", "")).strip(),
        atom.name,
    )


def is_disulfide(atom1, atom2) -> bool:
    """A covalent bond between two sulfur atoms in different residues."""
    return (
        atom1.element.number == 16
        and atom2.element.number == 16
        and atom1.residue is not atom2.residue
    )


def disulfide_summary(structure, records: set[frozenset]) -> dict[str, object]:
    """Disulfide bonds in the model, checked against the input's records."""
    bonded = [bond.atoms for bond in structure.bonds if is_disulfide(*bond.atoms)]
    bonded_keys = {frozenset(map(disulfide_atom_key, pair)) for pair in bonded}
    present = {disulfide_atom_key(atom) for atom in structure.atoms}
    def position(atom):
        return (display_chain_id(atom.residue.chain_id),
                residue_sort_value(atom.residue.number), disulfide_atom_key(atom))

    def label(atom):
        residue = atom.residue
        insertion = str(getattr(residue, "insertion_code", "")).strip()
        return (f"{display_chain_id(residue.chain_id)}:{residue.name}"
                f"{residue.number}{insertion}:{atom.name}")

    ordered = sorted((sorted(pair, key=position) for pair in bonded),
                     key=lambda pair: [position(atom) for atom in pair])
    return {
        "bonds": [" -- ".join(label(atom) for atom in pair) for pair in ordered],
        "in_input": len(bonded_keys & records),
        "not_in_input": len(bonded_keys - records),
        # Deposited disulfides whose two atoms are both in the model but unbonded.
        "input_not_bonded": len([
            pair for pair in records - bonded_keys if all(key in present for key in pair)
        ]),
    }


def export_covalent_bonds(
    structures, output_path: Path, definitions, disulfides: set[frozenset] | None = None
) -> tuple[int, int]:
    rows: list[dict[str, object]] = []
    for structure in structures:
        for bond in structure.bonds:
            atom1, atom2 = bond.atoms
            delta = atom1.scene_coord - atom2.scene_coord
            length = sqrt(sum(float(component) ** 2 for component in delta))

            row: dict[str, object] = {"model": model_label(structure)}
            row["bond_id"] = "--".join(sorted(
                [stable_atom_id(structure, atom1), stable_atom_id(structure, atom2)]
            ))
            row.update(covalent_atom_fields("atom1", atom1))
            row.update(covalent_atom_fields("atom2", atom2))
            row.update(covalent_annotation(atom1, atom2, definitions))
            disulfide = is_disulfide(atom1, atom2)
            row["is_disulfide"] = "yes" if disulfide else "no"
            row["disulfide_in_input"] = ""
            if disulfide:
                if disulfides is not None:
                    key = frozenset((disulfide_atom_key(atom1), disulfide_atom_key(atom2)))
                    row["disulfide_in_input"] = "yes" if key in disulfides else "no"
                if row["bond_order"] == "unknown":
                    row.update({
                        "bond_order": "single",
                        "is_aromatic": "no",
                        "annotation_source": "disulfide_single_bond_rule",
                    })
            row.update(
                {
                    "bond_length_A": f"{length:.4f}",
                    "same_residue": atom1.residue is atom2.residue,
                    "contains_hydrogen": (
                        atom1.element.number == 1 or atom2.element.number == 1
                    ),
                }
            )
            rows.append(row)

    rows.sort(
        key=lambda row: (
            str(row["model"]),
            str(row["atom1_chain"]),
            residue_sort_value(row["atom1_residue_number"]),
            str(row["atom1_name"]),
            str(row["atom2_chain"]),
            residue_sort_value(row["atom2_residue_number"]),
            str(row["atom2_name"]),
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COVALENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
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
    if idatm in SP3_IDATM:
        return 3
    if idatm in SP2_IDATM:
        return 2
    return None


def _ordered_neighbors(atom) -> list:
    """Covalent neighbors in file order (heavy atoms first), for determinism."""
    return sorted(
        atom.neighbors, key=lambda a: (a.element.number == 1, a.serial_number)
    )


def acceptor_base(acceptor):
    """The atom covalently bonded to the acceptor (first heavy-atom neighbor)."""
    neighbors = _ordered_neighbors(acceptor)
    return neighbors[0] if neighbors else None


def _xyz(atom) -> np.ndarray:
    return np.asarray(atom.scene_coord, dtype=float)


def _angle(a, b, c) -> float:
    """Angle a-b-c in radians."""
    u, v = _xyz(a) - _xyz(b), _xyz(c) - _xyz(b)
    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _sp2_plane_normal(center, fallback_a=None, fallback_b=None) -> np.ndarray | None:
    """Normal of the plane of an sp2 center's covalent neighbors (KGS rule)."""
    neighbors = [_xyz(a) for a in _ordered_neighbors(center)]
    if len(neighbors) >= 3:
        return _unit(np.cross(neighbors[1] - neighbors[0], neighbors[2] - neighbors[0]))
    if len(neighbors) >= 2:
        origin = _xyz(center)
        return _unit(np.cross(neighbors[1] - origin, neighbors[0] - origin))
    if fallback_a is not None:
        origin = _xyz(fallback_a)
        return _unit(np.cross(_xyz(center) - origin, _xyz(fallback_b) - origin))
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

    r = float(np.linalg.norm(_xyz(donor) - _xyz(acceptor)))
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
    if donor_sp == 3 and acceptor_sp == 3:
        angular = cos2_theta * np.cos(psi - MAYO_PSI0) ** 2
    elif donor_sp == 3 and acceptor_sp == 2:
        angular = cos2_theta * np.cos(psi) ** 2
    elif donor_sp == 2 and acceptor_sp == 3:
        angular = cos2_theta**2
    else:
        donor_normal = _sp2_plane_normal(donor)
        base_normal = _sp2_plane_normal(base, acceptor, hydrogen)
        if donor_normal is None:
            return None, "sp2 donor plane undefined (fewer than 2 neighbors)"
        phi = float(np.arccos(np.clip(np.dot(donor_normal, base_normal), -1.0, 1.0)))
        if phi < np.pi / 2:
            phi = np.pi - phi
        angular = cos2_theta * np.cos(max(phi, psi)) ** 2
    return float(distance_term * angular), ""


def _pair_key(structure, atom1, atom2) -> tuple[str, str]:
    return tuple(sorted((stable_atom_id(structure, atom1), stable_atom_id(structure, atom2))))


def hbond_pseudobond_index(structure) -> dict[tuple[str, str], list]:
    """ChimeraX H-bond pseudobonds keyed by their (unordered) endpoint atom IDs."""
    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    index: dict[tuple[str, str], list] = {}
    if group is not None:
        for pseudobond in group.pseudobonds:
            index.setdefault(_pair_key(structure, *pseudobond.atoms), []).append(pseudobond)
    return index


def pseudobond_hydrogen(structure, donor, acceptor, index):
    """The donor hydrogen ChimeraX drew the pseudobond from, else the nearest one."""
    for neighbor in _ordered_neighbors(donor):
        if neighbor.element.number == 1 and _pair_key(structure, neighbor, acceptor) in index:
            return neighbor
    return donor_hydrogen(donor, acceptor)


def structure_counts(structure) -> dict[str, int]:
    return {
        "atoms": len(structure.atoms),
        "covalent_bonds": len(structure.bonds),
        "residues": len(structure.residues),
    }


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
    distance_slop = rec_dist_slop if relaxed_criteria else 0.0
    angle_slop = rec_angle_slop if relaxed_criteria else 0.0
    pairs = find_hbonds(
        session,
        [structure],
        inter_model=False,
        intra_model=True,
        inter_submodel=False,
        dist_slop=distance_slop,
        angle_slop=angle_slop,
        status=True,
    )
    if not include_intraresidue:
        pairs = [(d, a) for d, a in pairs if d.residue is not a.residue]

    index = hbond_pseudobond_index(structure)
    rows: list[dict[str, object]] = []
    retained_keys: set = set()
    candidate_keys: set = set()
    for donor, acceptor in pairs:
        hydrogen = pseudobond_hydrogen(structure, donor, acceptor, index)
        energy, note = mayo_energy(donor, hydrogen, acceptor)
        retained = energy is not None and energy < cutoff
        key = None
        for end in (hydrogen, donor):
            if end is not None and _pair_key(structure, end, acceptor) in index:
                key = _pair_key(structure, end, acceptor)
                break
        if key is not None:
            candidate_keys.add(key)
            if retained:
                retained_keys.add(key)

        da_distance = distance(donor.scene_coord, acceptor.scene_coord)
        ha_distance = (
            distance(hydrogen.scene_coord, acceptor.scene_coord)
            if hydrogen is not None
            else None
        )
        angle = dha_angle(donor, hydrogen, acceptor)
        base = acceptor_base(acceptor)
        donor_sp, acceptor_sp = hybridization(donor), hybridization(acceptor)
        row: dict[str, object] = {"model": model_label(structure)}
        row.update(atom_fields("donor", donor))
        row.update(atom_fields("hydrogen", hydrogen))
        row.update(atom_fields("acceptor", acceptor))
        row.update(
            {
                "donor_acceptor_distance_A": f"{da_distance:.4f}",
                "hydrogen_acceptor_distance_A": (
                    f"{ha_distance:.4f}" if ha_distance is not None else ""
                ),
                "donor_hydrogen_acceptor_angle_deg": (
                    f"{angle:.2f}" if angle is not None else ""
                ),
                "same_residue": donor.residue is acceptor.residue,
                "same_chain": donor.residue.chain_id == acceptor.residue.chain_id,
                "involves_water": (
                    donor.residue.name in WATER_NAMES
                    or acceptor.residue.name in WATER_NAMES
                ),
                "criteria": "relaxed" if relaxed_criteria else "strict",
                "donor_hybridization": f"sp{donor_sp}" if donor_sp else "",
                "acceptor_hybridization": f"sp{acceptor_sp}" if acceptor_sp else "",
                "acceptor_base_atom": base.name if base is not None else "",
                "mayo_energy_kcal_mol": f"{energy:.4f}" if energy is not None else "",
                "retained": retained,
                "energy_note": note,
            }
        )
        rows.append(row)

    # A pseudobond is deleted only if no candidate using it is retained.
    to_delete = [pb for key in sorted(candidate_keys - retained_keys) for pb in index[key]]
    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    pseudobonds_before = len(group.pseudobonds) if group is not None else 0
    before = structure_counts(structure)
    for pseudobond in to_delete:
        # PseudobondGroup has delete_pseudobond (singular) in ChimeraX 1.12.
        group.delete_pseudobond(pseudobond)
    after = structure_counts(structure)
    pseudobonds_after = len(group.pseudobonds) if group is not None else 0
    if before != after:
        raise RuntimeError(
            f"Removing H-bond pseudobonds changed the structure: {before} -> {after}"
        )
    if pseudobonds_before - pseudobonds_after != len(to_delete):
        raise RuntimeError("Unexpected change in the H-bond pseudobond count.")

    rows.sort(
        key=lambda row: (
            str(row["model"]),
            str(row["donor_chain"]),
            residue_sort_value(row["donor_residue_number"]),
            str(row["donor_atom_name"]),
            str(row["acceptor_chain"]),
            residue_sort_value(row["acceptor_residue_number"]),
            str(row["acceptor_atom_name"]),
        )
    )
    summary = {
        "cutoff_kcal_mol": cutoff,
        "candidates": len(rows),
        "retained": sum(bool(row["retained"]) for row in rows),
        "excluded_by_energy": sum(
            bool(row["mayo_energy_kcal_mol"]) and not row["retained"] for row in rows
        ),
        "energy_not_computed": sum(not row["mayo_energy_kcal_mol"] for row in rows),
        "pseudobonds_before": pseudobonds_before,
        "pseudobonds_removed": len(to_delete),
        "pseudobonds_after": pseudobonds_after,
        "pseudobonds_without_candidate": len(set(index) - candidate_keys),
    }
    return rows, summary


def export_hydrogen_bonds(rows, output_path: Path) -> None:
    """Write every H-bond candidate, retained or not, with its Mayo energy."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=HYDROGEN_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def chain_class(polymer_types: set[int]) -> str:
    if polymer_types == {Residue.PT_AMINO}:
        return "protein"
    if polymer_types == {Residue.PT_NUCLEIC}:
        return "nucleic acid"
    if polymer_types:
        return "mixed polymer"
    return "non-polymer"


def inspect_atomic_structure(structure: AtomicStructure) -> dict[str, object]:
    residues = list(structure.residues)
    chain_groups: dict[str, list] = {}
    for residue in residues:
        chain_id = display_chain_id(residue.chain_id)
        chain_groups.setdefault(chain_id, []).append(residue)

    chain_descriptions = {
        display_chain_id(chain.chain_id): str(getattr(chain, "description", "") or "")
        for chain in structure.chains
    }
    chains: list[dict[str, object]] = []
    for chain_id, chain_residues in sorted(chain_groups.items()):
        polymer = [
            residue
            for residue in chain_residues
            if residue.polymer_type != Residue.PT_NONE
        ]
        nonpolymer = [
            residue
            for residue in chain_residues
            if residue.polymer_type == Residue.PT_NONE and not is_water(residue)
        ]
        waters = [residue for residue in chain_residues if is_water(residue)]
        chains.append(
            {
                "chain_id": chain_id,
                "class": chain_class({residue.polymer_type for residue in polymer}),
                "polymer_residues": len(polymer),
                "nonpolymer_residues": len(nonpolymer),
                "water_residues": len(waters),
                "atoms": sum(len(residue.atoms) for residue in chain_residues),
                "description": chain_descriptions.get(chain_id, ""),
            }
        )

    components: list[dict[str, object]] = []
    water_residues = []
    for residue in residues:
        if residue.polymer_type != Residue.PT_NONE:
            continue
        if is_water(residue):
            water_residues.append(residue)
            continue
        components.append(
            {
                "id": residue_id(residue),
                "chain_id": display_chain_id(residue.chain_id),
                "residue_name": residue.name,
                "residue_number": residue.number,
                "insertion_code": str(
                    getattr(residue, "insertion_code", "")
                ).strip(),
                "class": component_class(residue),
                "atoms": len(residue.atoms),
            }
        )
    components.sort(
        key=lambda item: (
            str(item["chain_id"]),
            residue_sort_value(item["residue_number"]),
            str(item["residue_name"]),
        )
    )

    warnings: list[str] = []
    alternate_residues = {
        residue_id(atom.residue)
        for atom in structure.atoms
        if getattr(atom, "num_alt_locs", 0) > 1
    }
    if alternate_residues:
        preview = ", ".join(sorted(alternate_residues)[:8])
        suffix = " ..." if len(alternate_residues) > 8 else ""
        warnings.append(
            f"Alternate locations occur in {len(alternate_residues)} residue(s): "
            f"{preview}{suffix}"
        )

    missing_heavy = []
    for residue in residues:
        if residue.polymer_type == Residue.PT_NONE:
            continue
        try:
            if residue.is_missing_heavy_template_atoms():
                missing_heavy.append(residue_id(residue))
        except RuntimeError:
            continue
    if missing_heavy:
        preview = ", ".join(missing_heavy[:8])
        suffix = " ..." if len(missing_heavy) > 8 else ""
        warnings.append(
            f"Missing heavy atoms detected in {len(missing_heavy)} residue(s): "
            f"{preview}{suffix}"
        )

    for chain in structure.chains:
        missing_count = max(0, chain.num_residues - chain.num_existing_residues)
        if missing_count:
            warnings.append(
                f"Chain {display_chain_id(chain.chain_id)} has "
                f"{missing_count} unresolved residue position(s)."
            )
    if len(structure.bonds) == 0:
        warnings.append("No covalent bonds were found or inferred on import.")
    if getattr(structure, "num_coordsets", 1) > 1:
        warnings.append(
            f"The model contains {structure.num_coordsets} coordinate sets; "
            "the active coordinate set will be used for tabular exports."
        )

    return {
        "model_id": model_label(structure),
        "name": structure.name,
        "atoms": len(structure.atoms),
        "residues": len(residues),
        "covalent_bonds": len(structure.bonds),
        "chains": chains,
        "components": components,
        "waters": {
            "residues": len(water_residues),
            "atoms": sum(len(residue.atoms) for residue in water_residues),
        },
        "warnings": warnings,
    }


def inspection_manifest(input_path: Path, structures) -> dict[str, object]:
    models = [inspect_atomic_structure(structure) for structure in structures]
    if len(models) > 1:
        for model in models:
            model["warnings"].insert(
                0,
                f"The file contains {len(models)} atomic models; select one explicitly.",
            )
    return {
        "schema_version": 1,
        "input_path": str(input_path),
        "models": models,
    }


def format_curation_report(report: dict[str, object]) -> str:
    """Render the exported audit information as a readable text report."""
    lines = [
        "Protein curation report",
        "=======================",
        "",
        f"Input: {report.get('input_source') or report['input_path']}",
        f"Selected model: {report['selected_model']} "
        f"(ChimeraX #{report['selected_model_id']})",
        "Selected chains: " + ", ".join(report["selected_chains"]),
        "Kept components: "
        + (", ".join(report["kept_components"]) or "none"),
        f"Solvent handling: {str(report['solvent_handling']).replace('_', ' ')}",
        f"Protonation: {report['protonation']}",
        f"Hydrogen-bond criteria: {report['hbond_criteria']}",
        "Include intra-residue hydrogen bonds: "
        + ("yes" if report["include_intraresidue_hbonds"] else "no"),
        "",
        "Warnings",
        "--------",
    ]

    warnings = report["warnings"]
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- none")

    removed = report["removed"]
    removed_components = removed.get("components", [])
    lines.extend(
        [
            "",
            "Removed",
            "-------",
            f"- Polymer residues: {removed.get('polymer_residues', 0)}",
            "- Components: "
            + (", ".join(removed_components) if removed_components else "none"),
            f"- Solvent residues: {removed.get('solvent_residues', 0)}",
            f"- Solvent atoms: {removed.get('solvent_atoms', 0)}",
            "",
            "Counts",
            "------",
        ]
    )
    for name, value in report["counts"].items():
        lines.append(f"- {name.replace('_', ' ').capitalize()}: {value}")

    disulfides = report.get("disulfides")
    if disulfides is not None:
        lines.extend(["", "Disulfide bonds", "---------------"])
        lines.append(
            f"- In model: {len(disulfides['bonds'])} "
            f"({disulfides['in_input']} listed in input _struct_conn, "
            f"{disulfides['not_in_input']} not listed)"
        )
        lines.extend(f"  - {pair}" for pair in disulfides["bonds"])
        if disulfides["input_not_bonded"]:
            lines.append(
                f"- Listed in input but not bonded in model: {disulfides['input_not_bonded']}"
            )
        if disulfides["symmetry_records"]:
            lines.append(
                f"- Input disulfides to a symmetry mate (not in model): "
                f"{disulfides['symmetry_records']}"
            )

    energy_filter = report.get("hbond_energy_filter")
    if energy_filter:
        lines.extend(
            [
                "",
                "Hydrogen-bond energy filter",
                "---------------------------",
                "- Function: Mayo (Dahiyat, Gordon & Mayo 1997), as implemented in KGS",
                f"- Rule: retain if energy < {energy_filter['cutoff_kcal_mol']} kcal/mol",
                f"- Candidates: {energy_filter['candidates']}",
                f"- Retained: {energy_filter['retained']}",
                f"- Excluded by energy: {energy_filter['excluded_by_energy']}",
                f"- Excluded, energy not computed: {energy_filter['energy_not_computed']}",
                "- ChimeraX H-bond pseudobonds: "
                f"{energy_filter['pseudobonds_before']} found, "
                f"{energy_filter['pseudobonds_removed']} removed, "
                f"{energy_filter['pseudobonds_after']} in saved session",
            ]
        )

    lines.extend(["", "Output files", "------------"])
    for name, value in report["outputs"].items():
        lines.append(f"- {name.replace('_', ' ').capitalize()}: {value}")
    lines.append("")
    return "\n".join(lines)


def curate_model(structure: AtomicStructure, job: dict) -> dict[str, object]:
    selected_chains = set(job["selected_chains"])
    kept_components = set(job["kept_components"])
    removed = {
        "polymer_residues": 0,
        "components": [],
        "solvent_residues": 0,
        "solvent_atoms": 0,
    }

    residues_to_remove = []
    for residue in list(structure.residues):
        if residue.polymer_type != Residue.PT_NONE:
            keep = display_chain_id(residue.chain_id) in selected_chains
            if not keep:
                removed["polymer_residues"] += 1
        elif is_water(residue):
            # Solvent is handled separately with ChimeraX's native
            # ``delete solvent`` command when the user explicitly requests it.
            keep = True
        else:
            keep = residue_id(residue) in kept_components
            if not keep:
                removed["components"].append(residue_id(residue))
        if not keep:
            residues_to_remove.append(residue)

    for residue in residues_to_remove:
        structure.delete_residue(residue)
    if len(structure.atoms) == 0:
        raise RuntimeError("Curation removed every atom from the selected model.")
    return removed


def main(session) -> None:
    args = parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    input_path = Path(job["input_path"])
    run(session, f"open {command_path(input_path)}")
    structures = session.models.list(type=AtomicStructure)
    if not structures:
        raise RuntimeError(f"No atomic structure was read from {input_path}")

    action = job.get("action", "curate")
    if action == "inspect":
        output_path = Path(job["inspection_output"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(inspection_manifest(input_path, structures), indent=2),
            encoding="utf-8",
        )
        session.logger.info(f"Wrote structure inspection to {output_path}")
        return
    if action != "curate":
        raise RuntimeError(f"Unsupported worker action: {action}")

    model_number = int(job["model_number"])
    if model_number < 1 or model_number > len(structures):
        raise RuntimeError(
            f"Model {model_number} is unavailable; found {len(structures)} model(s)."
        )
    structure = structures[model_number - 1]
    other_structures = [item for item in structures if item is not structure]
    if other_structures:
        session.models.close(other_structures)

    structure_output = Path(job["structure_output"])
    session_output = Path(job["session_output"])
    atom_output = Path(job["atom_output"])
    covalent_output = Path(job["covalent_output"])
    hydrogen_output = Path(job["hydrogen_output"])
    report_output = Path(job["report_output"])

    before_atoms = len(structure.atoms)
    before_residues = len(structure.residues)
    removed = curate_model(structure, job)
    if job.get("delete_solvent", False):
        atoms_before_solvent_deletion = len(structure.atoms)
        residues_before_solvent_deletion = len(structure.residues)
        run(session, "delete solvent")
        removed["solvent_residues"] = (
            residues_before_solvent_deletion - len(structure.residues)
        )
        removed["solvent_atoms"] = (
            atoms_before_solvent_deletion - len(structure.atoms)
        )
    retained_before_hydrogenation = len(structure.atoms)

    run(session, f"addh #{model_label(structure)}")

    relax_value = "true" if job["relaxed_hbonds"] else "false"
    intraresidue_value = "true" if job["include_intraresidue"] else "false"
    run(
        session,
        f"hbonds #{model_label(structure)} interModel false "
        f"interSubmodel false relax {relax_value} "
        f"intraRes {intraresidue_value} makePseudobonds true",
    )
    # Keep only H-bonds whose Mayo energy is below the cutoff; this deletes
    # the other pseudobonds before the session is saved.
    hbond_rows, energy_filter = filter_hbonds_by_mayo_energy(
        session,
        structure,
        relaxed_criteria=bool(job["relaxed_hbonds"]),
        include_intraresidue=bool(job["include_intraresidue"]),
    )

    run(session, f"hide #{model_label(structure)} cartoons")
    run(session, f"show #{model_label(structure)} atoms")

    structure_output.parent.mkdir(parents=True, exist_ok=True)
    run(session, f"save {command_path(structure_output)} format mmcif")
    run(session, f"save {command_path(session_output)}")

    selected_structures = [structure]
    atom_count = export_atoms(selected_structures, atom_output)
    definitions = read_bond_definitions(input_path)
    disulfide_records, symmetry_disulfides = read_disulfide_records(input_path)
    covalent_count, unknown_orders = export_covalent_bonds(
        selected_structures, covalent_output, definitions, disulfide_records
    )
    disulfides = disulfide_summary(structure, disulfide_records)
    disulfides["symmetry_records"] = symmetry_disulfides
    export_hydrogen_bonds(hbond_rows, hydrogen_output)
    hydrogen_count = len(hbond_rows)
    without_hydrogen = sum(not row["hydrogen_atom_name"] for row in hbond_rows)

    inspection = job.get("inspection", {})
    inspected_models = inspection.get("models", [])
    model_warnings = (
        inspected_models[model_number - 1].get("warnings", [])
        if model_number <= len(inspected_models)
        else []
    )
    if unknown_orders:
        warning = (
            f"{unknown_orders} covalent bond(s) have unknown bond order. "
            "Annotations use input component templates and a single-bond rule for "
            "hydrogens; inter-residue bonds and unmatched heavy-atom bonds remain unknown."
        )
        model_warnings = [*model_warnings, warning]
        session.logger.warning(warning)
    if disulfides["input_not_bonded"]:
        warning = (
            f"{disulfides['input_not_bonded']} disulfide(s) listed in the input's "
            "_struct_conn are not bonded in the model."
        )
        model_warnings = [*model_warnings, warning]
        session.logger.warning(warning)
    if disulfides["not_in_input"]:
        warning = (
            f"{disulfides['not_in_input']} S-S bond(s) in the model are not listed as "
            "disulfides in the input's _struct_conn (disulfide_in_input = no)."
        )
        model_warnings = [*model_warnings, warning]
        session.logger.warning(warning)
    if energy_filter["energy_not_computed"]:
        warning = (
            f"{energy_filter['energy_not_computed']} H-bond(s) have no Mayo energy "
            "(see energy_note in the H-bond CSV) and were not retained."
        )
        model_warnings = [*model_warnings, warning]
        session.logger.warning(warning)
    if energy_filter["pseudobonds_without_candidate"]:
        warning = (
            f"{energy_filter['pseudobonds_without_candidate']} ChimeraX H-bond "
            "pseudobond(s) had no matching candidate and were left unfiltered."
        )
        model_warnings = [*model_warnings, warning]
        session.logger.warning(warning)
    report = {
        "schema_version": 1,
        "input_path": str(input_path),
        "input_source": job.get("input_source", str(input_path)),
        "selected_model": model_number,
        "selected_model_id": model_label(structure),
        "selected_chains": job["selected_chains"],
        "kept_components": job["kept_components"],
        "solvent_handling": (
            "delete_all" if job.get("delete_solvent", False) else "keep_all"
        ),
        "protonation": job.get("protonation", "ChimeraX addh defaults"),
        "hbond_criteria": "relaxed" if job["relaxed_hbonds"] else "strict",
        "include_intraresidue_hbonds": bool(job["include_intraresidue"]),
        "warnings": model_warnings,
        "removed": removed,
        "hbond_energy_filter": energy_filter,
        "disulfides": disulfides,
        "counts": {
            "input_atoms": before_atoms,
            "input_residues": before_residues,
            "atoms_before_hydrogenation": retained_before_hydrogenation,
            "exported_atoms": atom_count,
            "exported_covalent_bonds": covalent_count,
            "covalent_bonds_with_unknown_order": unknown_orders,
            "disulfide_bonds": len(disulfides["bonds"]),
            "exported_hydrogen_bonds": hydrogen_count,
            "retained_hydrogen_bonds": energy_filter["retained"],
            "chimerax_hbond_pseudobonds": energy_filter["pseudobonds_after"],
            "hydrogen_bonds_without_explicit_hydrogen": without_hydrogen,
        },
        "outputs": job.get(
            "final_outputs",
            {
                "cleaned_structure": str(structure_output),
                "chimerax_session": str(session_output),
                "atoms": str(atom_output),
                "covalent_bonds": str(covalent_output),
                "hydrogen_bonds": str(hydrogen_output),
                "curation_report": str(report_output),
            },
        ),
    }
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(format_curation_report(report), encoding="utf-8")
    session.logger.info(
        f"Pipeline complete for {input_path}: {atom_count} atoms, "
        f"{covalent_count} covalent bonds, "
        f"{hydrogen_count} hydrogen bonds ({energy_filter['retained']} retained "
        f"by Mayo energy < {energy_filter['cutoff_kcal_mol']} kcal/mol), "
        f"{without_hydrogen} without an explicit donor hydrogen."
    )


if "session" in globals():
    main(session)
