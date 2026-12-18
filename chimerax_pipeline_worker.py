"""Runs inside ChimeraX. Reads the job file written by run_pipeline.py and
either inspects the structure or curates it."""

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

# Columns of the three CSV tables.
ATOM_COLUMNS = [
    "atom_id", "stable_atom_id", "model", "serial", "chain", "residue_name",
    "residue_number", "insertion_code", "atom_name", "element", "alt_loc",
    "occupancy", "x", "y", "z", "is_hydrogen",
]

COVALENT_COLUMNS = [
    "bond_id", "model",
    "atom1_serial", "atom1_chain", "atom1_residue_name", "atom1_residue_number",
    "atom1_insertion_code", "atom1_name", "atom1_element",
    "atom2_serial", "atom2_chain", "atom2_residue_name", "atom2_residue_number",
    "atom2_insertion_code", "atom2_name", "atom2_element",
    "bond_length_A", "same_residue", "contains_hydrogen",
    "bond_order", "is_aromatic", "annotation_source",
    "is_disulfide", "disulfide_in_input",
]

HYDROGEN_COLUMNS = [
    "model",
    "donor_serial", "donor_chain", "donor_residue_name", "donor_residue_number",
    "donor_insertion_code", "donor_atom_name", "donor_element",
    "hydrogen_serial", "hydrogen_chain", "hydrogen_residue_name",
    "hydrogen_residue_number", "hydrogen_insertion_code", "hydrogen_atom_name",
    "hydrogen_element",
    "acceptor_serial", "acceptor_chain", "acceptor_residue_name",
    "acceptor_residue_number", "acceptor_insertion_code", "acceptor_atom_name",
    "acceptor_element",
    "donor_acceptor_distance_A", "hydrogen_acceptor_distance_A",
    "donor_hydrogen_acceptor_angle_deg",
    "same_residue", "same_chain", "involves_water", "criteria",
    "donor_hybridization", "acceptor_hybridization", "acceptor_base_atom",
    "mayo_energy_kcal_mol", "retained", "energy_note",
]


# names and IDs

def command_path(path: Path) -> str:
    """Quote a file path so it can be used inside a ChimeraX command."""
    return json.dumps(str(path))


def model_label(structure: AtomicStructure) -> str:
    """ChimeraX model number as text, e.g. "1" or "1.2"."""
    return ".".join(str(part) for part in structure.id)


def display_chain_id(chain_id: str) -> str:
    """Chain ID to show and select by; a blank chain ID becomes "_"."""
    return chain_id.strip() or "_"


def insertion_code(residue) -> str:
    """The residue's insertion code (e.g. "A" in residue 52A), or ""."""
    return str(getattr(residue, "insertion_code", "")).strip()


def residue_id(residue) -> str:
    """Readable residue ID, e.g. "A:200:XK2" (chain:number:name)."""
    chain = display_chain_id(residue.chain_id)
    return f"{chain}:{residue.number}{insertion_code(residue)}:{residue.name}"


def stable_atom_id(structure: AtomicStructure, atom) -> str:
    """Atom ID that does not depend on file order, e.g. "1:A:25:ASP:OD1:."."""
    alt_loc = str(getattr(atom, "alt_loc", "")).strip() or "."
    return f"{model_label(structure)}:{residue_id(atom.residue)}:{atom.name}:{alt_loc}"


def residue_sort_value(value):
    """Sort key that puts residue numbers in numeric order."""
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


# atoms and geometry

def is_hydrogen(atom) -> bool:
    return atom.element.number == 1


def is_water(residue) -> bool:
    categories = {atom.structure_category for atom in residue.atoms}
    return residue.name in Residue.water_res_names or "solvent" in categories


def coordinates(atom) -> np.ndarray:
    """The atom's x, y, z position as a numpy array."""
    return np.asarray(atom.scene_coord, dtype=float)


def distance(atom1, atom2) -> float:
    """Distance between two atoms, in Angstrom."""
    return float(np.linalg.norm(coordinates(atom1) - coordinates(atom2)))


def bond_angle(a, b, c) -> float:
    """The angle a-b-c (at atom b), in radians."""
    b_to_a = coordinates(a) - coordinates(b)
    b_to_c = coordinates(c) - coordinates(b)
    cosine = np.dot(b_to_a, b_to_c) / (np.linalg.norm(b_to_a) * np.linalg.norm(b_to_c))
    # Rounding can push the cosine just past 1.
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.arccos(cosine))


def atom_fields(prefix: str, atom, name_field: str = "atom_name") -> dict[str, object]:
    """CSV columns for one atom, e.g. donor_serial, donor_chain. Blank if atom is None."""
    if atom is None:
        return {
            f"{prefix}_serial": "",
            f"{prefix}_chain": "",
            f"{prefix}_residue_name": "",
            f"{prefix}_residue_number": "",
            f"{prefix}_insertion_code": "",
            f"{prefix}_{name_field}": "",
            f"{prefix}_element": "",
        }
    residue = atom.residue
    return {
        f"{prefix}_serial": getattr(atom, "serial_number", ""),
        f"{prefix}_chain": display_chain_id(residue.chain_id),
        f"{prefix}_residue_name": residue.name,
        f"{prefix}_residue_number": residue.number,
        f"{prefix}_insertion_code": getattr(residue, "insertion_code", ""),
        f"{prefix}_{name_field}": atom.name,
        f"{prefix}_element": atom.element.name,
    }


# files

def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_cif_table(input_path: Path, table_name: str, fields: list[str]) -> list[list[str]]:
    """Read one table (e.g. "chem_comp_bond") from an mmCIF file, one list per row."""
    if input_path.suffix.lower() == ".gz":
        with tempfile.TemporaryDirectory(prefix="cif_table_") as directory:
            unpacked = Path(directory) / "input.cif"
            with gzip.open(input_path, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target)
            return read_cif_table(unpacked, table_name, fields)

    rows = []
    for table in get_cif_tables(str(input_path), [table_name]):
        if table:
            rows.extend(table.fields(fields, allow_missing_fields=True))
    return rows


def cif_value(value) -> str:
    """Turn the mmCIF missing values "?" and "." into ""."""
    value = str(value).strip()
    if value in {"?", "."}:
        return ""
    return value


# Atom table

def export_atoms(structures, output_path: Path) -> int:
    """Write the atom table; return the number of atoms."""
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


# Covalent bonds

BOND_ORDERS = {
    "sing": "single",
    "doub": "double",
    "trip": "triple",
    "arom": "aromatic",
    "delo": "delocalized",
}
AROMATIC_FLAGS = {"Y": "yes", "N": "no"}


def read_bond_definitions(input_path: Path) -> dict:
    """Bond orders from _chem_comp_bond, e.g. ("ALA", {"C", "O"}) -> ("double", "no")."""
    fields = ["comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"]
    definitions = {}
    for component, name1, name2, order_code, aromatic_flag in read_cif_table(
        input_path, "chem_comp_bond", fields
    ):
        key = (component, frozenset((name1, name2)))
        order = BOND_ORDERS.get(order_code.lower(), "unknown")
        aromatic = AROMATIC_FLAGS.get(aromatic_flag.upper(), "unknown")
        annotation = (order, aromatic)
        # Same bond listed twice with different orders: unknown.
        if key in definitions and definitions[key] != annotation:
            annotation = ("unknown", "unknown")
        definitions[key] = annotation
    return definitions


def covalent_annotation(atom1, atom2, definitions) -> dict[str, str]:
    """Bond order, aromaticity and where they came from, for one bond."""
    same_residue = atom1.residue is atom2.residue
    key = (atom1.residue.name, frozenset((atom1.name, atom2.name)))
    if same_residue and key in definitions:
        order, aromatic = definitions[key]
        source = "input_chem_comp_bond"
    elif is_hydrogen(atom1) or is_hydrogen(atom2):
        # Bonds to hydrogen are single.
        order, aromatic, source = "single", "no", "hydrogen_single_bond_rule"
    else:
        order, aromatic, source = "unknown", "unknown", "unknown"
    return {"bond_order": order, "is_aromatic": aromatic, "annotation_source": source}


# Disulfides

def read_disulfide_records(input_path: Path) -> tuple[set[frozenset], int]:
    """Disulfides listed in _struct_conn.

    Returns (pairs, symmetry_records). Disulfides to a symmetry copy are only counted.
    """
    fields = [
        "conn_type_id",
        "ptnr1_auth_asym_id", "ptnr1_auth_seq_id", "pdbx_ptnr1_PDB_ins_code",
        "ptnr1_label_atom_id", "ptnr1_symmetry",
        "ptnr2_auth_asym_id", "ptnr2_auth_seq_id", "pdbx_ptnr2_PDB_ins_code",
        "ptnr2_label_atom_id", "ptnr2_symmetry",
    ]
    pairs = set()
    symmetry_records = 0
    for row in read_cif_table(input_path, "struct_conn", fields):
        record = dict(zip(fields, row))
        if record["conn_type_id"].lower() != "disulf":
            continue

        # "1_555" or blank means both atoms are in the model.
        symmetry1 = cif_value(record["ptnr1_symmetry"])
        symmetry2 = cif_value(record["ptnr2_symmetry"])
        if symmetry1 not in {"", "1_555"} or symmetry2 not in {"", "1_555"}:
            symmetry_records += 1
            continue

        atom1 = (
            cif_value(record["ptnr1_auth_asym_id"]),
            cif_value(record["ptnr1_auth_seq_id"]),
            cif_value(record["pdbx_ptnr1_PDB_ins_code"]),
            cif_value(record["ptnr1_label_atom_id"]),
        )
        atom2 = (
            cif_value(record["ptnr2_auth_asym_id"]),
            cif_value(record["ptnr2_auth_seq_id"]),
            cif_value(record["pdbx_ptnr2_PDB_ins_code"]),
            cif_value(record["ptnr2_label_atom_id"]),
        )
        pairs.add(frozenset((atom1, atom2)))
    return pairs, symmetry_records


def disulfide_atom_key(atom) -> tuple[str, str, str, str]:
    """(chain, residue number, insertion code, atom name)."""
    residue = atom.residue
    return (str(residue.chain_id).strip(), str(residue.number), insertion_code(residue),
            atom.name)


def is_disulfide(atom1, atom2) -> bool:
    """True for an S-S bond between two residues."""
    both_sulfur = atom1.element.number == 16 and atom2.element.number == 16
    return both_sulfur and atom1.residue is not atom2.residue


def _disulfide_atom_position(atom):
    """Sort key: chain, then residue number."""
    return (display_chain_id(atom.residue.chain_id),
            residue_sort_value(atom.residue.number),
            disulfide_atom_key(atom))


def _disulfide_atom_label(atom) -> str:
    """e.g. "A:CYS6:SG"."""
    residue = atom.residue
    chain = display_chain_id(residue.chain_id)
    return f"{chain}:{residue.name}{residue.number}{insertion_code(residue)}:{atom.name}"


def disulfide_summary(structure, records: set[frozenset]) -> dict[str, object]:
    """The model's disulfides compared with the input's records."""
    bonded_pairs = []
    for bond in structure.bonds:
        if is_disulfide(*bond.atoms):
            pair = sorted(bond.atoms, key=_disulfide_atom_position)
            bonded_pairs.append(pair)
    bonded_pairs.sort(key=lambda pair: [_disulfide_atom_position(atom) for atom in pair])

    bonded_keys = set()
    for atom1, atom2 in bonded_pairs:
        bonded_keys.add(frozenset((disulfide_atom_key(atom1), disulfide_atom_key(atom2))))

    atoms_in_model = {disulfide_atom_key(atom) for atom in structure.atoms}
    input_not_bonded = 0
    for record in records - bonded_keys:
        if all(atom_key in atoms_in_model for atom_key in record):
            input_not_bonded += 1

    labels = []
    for atom1, atom2 in bonded_pairs:
        labels.append(f"{_disulfide_atom_label(atom1)} -- {_disulfide_atom_label(atom2)}")

    return {
        "bonds": labels,
        "in_input": len(bonded_keys & records),
        "not_in_input": len(bonded_keys - records),
        "input_not_bonded": input_not_bonded,
    }


# Covalent bond table

def export_covalent_bonds(
    structures, output_path: Path, definitions, disulfides: set[frozenset] | None = None
) -> tuple[int, int]:
    """Write the covalent bond table; return (bonds, bonds with unknown order)."""
    rows = []
    for structure in structures:
        for bond in structure.bonds:
            atom1, atom2 = bond.atoms
            atom_ids = sorted([stable_atom_id(structure, atom1), stable_atom_id(structure, atom2)])
            row = {
                "bond_id": "--".join(atom_ids),
                "model": model_label(structure),
                "bond_length_A": f"{distance(atom1, atom2):.4f}",
                "same_residue": atom1.residue is atom2.residue,
                "contains_hydrogen": is_hydrogen(atom1) or is_hydrogen(atom2),
                "is_disulfide": "no",
                "disulfide_in_input": "",
            }
            row.update(atom_fields("atom1", atom1, name_field="name"))
            row.update(atom_fields("atom2", atom2, name_field="name"))
            row.update(covalent_annotation(atom1, atom2, definitions))

            if is_disulfide(atom1, atom2):
                row["is_disulfide"] = "yes"
                if disulfides is not None:
                    key = frozenset((disulfide_atom_key(atom1), disulfide_atom_key(atom2)))
                    row["disulfide_in_input"] = "yes" if key in disulfides else "no"
                if row["bond_order"] == "unknown":
                    row["bond_order"] = "single"
                    row["is_aromatic"] = "no"
                    row["annotation_source"] = "disulfide_single_bond_rule"
            rows.append(row)

    rows.sort(key=lambda row: (
        str(row["model"]),
        str(row["atom1_chain"]), residue_sort_value(row["atom1_residue_number"]),
        str(row["atom1_name"]),
        str(row["atom2_chain"]), residue_sort_value(row["atom2_residue_number"]),
        str(row["atom2_name"]),
    ))
    write_csv(output_path, COVALENT_COLUMNS, rows)
    unknown_orders = sum(1 for row in rows if row["bond_order"] == "unknown")
    return len(rows), unknown_orders


# Mayo H-bond energy (Dahiyat, Gordon & Mayo 1997), as in KGS kgs_prepare.py

MAYO_D0_KCAL = 8.0
MAYO_R0_A = 2.8
MAYO_PSI0 = np.radians(109.5)
MAYO_ENERGY_CUTOFF_KCAL = -1.0  # KGS default

# Hybridization from ChimeraX atom types.
SP3_IDATM = {"C3", "N3+", "N3", "O3", "S3+", "S3", "P3+"}
SP2_IDATM = {"C2", "Car", "Cac", "N2+", "N2", "Npl", "Ng+", "Ntr", "O2", "O3-", "O2-", "S2"}


def hybridization(atom) -> int | None:
    """3 for sp3, 2 for sp2, otherwise None."""
    idatm_type = getattr(atom, "idatm_type", "")
    if idatm_type in SP3_IDATM:
        return 3
    if idatm_type in SP2_IDATM:
        return 2
    return None


def neighbors_in_file_order(atom) -> list:
    """Bonded neighbors, heavy atoms first, in serial number order."""
    return sorted(atom.neighbors, key=lambda neighbor: (is_hydrogen(neighbor),
                                                        neighbor.serial_number))


def acceptor_base(acceptor):
    """The atom bonded to the acceptor, e.g. the C of C=O."""
    neighbors = neighbors_in_file_order(acceptor)
    if not neighbors:
        return None
    return neighbors[0]


def unit_normal(origin, point1, point2) -> np.ndarray:
    """Unit vector perpendicular to the plane through three points."""
    normal = np.cross(point1 - origin, point2 - origin)
    return normal / np.linalg.norm(normal)


def sp2_plane_normal(center, acceptor=None, hydrogen=None) -> np.ndarray | None:
    """Normal of the plane of an sp2 atom and its neighbors, as in KGS."""
    neighbor_coords = [coordinates(neighbor) for neighbor in neighbors_in_file_order(center)]
    if len(neighbor_coords) >= 3:
        return unit_normal(neighbor_coords[0], neighbor_coords[1], neighbor_coords[2])
    if len(neighbor_coords) == 2:
        return unit_normal(coordinates(center), neighbor_coords[1], neighbor_coords[0])
    if acceptor is not None:
        return unit_normal(coordinates(acceptor), coordinates(center), coordinates(hydrogen))
    return None


def mayo_energy(donor, hydrogen, acceptor) -> tuple[float | None, str]:
    """Mayo energy in kcal/mol. Returns (energy, "") or (None, reason)."""
    if hydrogen is None:
        return None, "no explicit donor hydrogen"
    base = acceptor_base(acceptor)
    if base is None:
        return None, "acceptor has no bonded base atom"
    donor_sp = hybridization(donor)
    acceptor_sp = hybridization(acceptor)
    if donor_sp is None or acceptor_sp is None:
        donor_type = getattr(donor, "idatm_type", "?")
        acceptor_type = getattr(acceptor, "idatm_type", "?")
        return None, (f"unsupported hybridization (donor {donor_type}, "
                      f"acceptor {acceptor_type})")

    r = distance(donor, acceptor)
    theta = bond_angle(donor, hydrogen, acceptor)
    psi = bond_angle(hydrogen, acceptor, base)

    # Limits from KGS.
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
        angular_term = cos2_theta * np.cos(psi - MAYO_PSI0) ** 2
    elif donor_sp == 3 and acceptor_sp == 2:
        angular_term = cos2_theta * np.cos(psi) ** 2
    elif donor_sp == 2 and acceptor_sp == 3:
        angular_term = cos2_theta ** 2
    else:
        donor_normal = sp2_plane_normal(donor)
        if donor_normal is None:
            return None, "sp2 donor plane undefined (fewer than 2 neighbors)"
        base_normal = sp2_plane_normal(base, acceptor, hydrogen)
        # phi: angle between the two sp2 planes.
        cosine = np.clip(np.dot(donor_normal, base_normal), -1.0, 1.0)
        phi = float(np.arccos(cosine))
        if phi < np.pi / 2:
            phi = np.pi - phi
        angular_term = cos2_theta * np.cos(max(phi, psi)) ** 2

    return float(distance_term * angular_term), ""


# H-bond filter. ChimeraX draws each H-bond as a pseudobond; weak ones are deleted.

def atom_pair_key(structure, atom1, atom2) -> tuple[str, str]:
    """Sorted stable IDs of two atoms."""
    return tuple(sorted([stable_atom_id(structure, atom1), stable_atom_id(structure, atom2)]))


def hbond_pseudobonds_by_atoms(structure) -> dict[tuple[str, str], list]:
    """The model's H-bond pseudobonds, keyed by atom_pair_key."""
    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    if group is None:
        return {}
    pseudobonds_by_atoms = {}
    for pseudobond in group.pseudobonds:
        key = atom_pair_key(structure, *pseudobond.atoms)
        pseudobonds_by_atoms.setdefault(key, []).append(pseudobond)
    return pseudobonds_by_atoms


def choose_hydrogen(structure, donor, acceptor, pseudobonds_by_atoms):
    """The donor hydrogen ChimeraX drew the H-bond from, else the closest one."""
    hydrogens = [atom for atom in neighbors_in_file_order(donor) if is_hydrogen(atom)]
    for hydrogen in hydrogens:
        if atom_pair_key(structure, hydrogen, acceptor) in pseudobonds_by_atoms:
            return hydrogen
    if not hydrogens:
        return None
    return min(hydrogens, key=lambda hydrogen: distance(hydrogen, acceptor))


def find_pseudobond_key(structure, donor, hydrogen, acceptor, pseudobonds_by_atoms):
    """Key of the pseudobond for this H-bond, or None."""
    for end in (hydrogen, donor):
        if end is None:
            continue
        key = atom_pair_key(structure, end, acceptor)
        if key in pseudobonds_by_atoms:
            return key
    return None


def hbond_row(structure, donor, hydrogen, acceptor, energy, note, retained,
              relaxed_criteria) -> dict[str, object]:
    """One row of the hydrogen-bond CSV table."""
    base = acceptor_base(acceptor)
    donor_sp = hybridization(donor)
    acceptor_sp = hybridization(acceptor)

    hydrogen_acceptor_distance = ""
    dha_angle = ""
    if hydrogen is not None:
        hydrogen_acceptor_distance = f"{distance(hydrogen, acceptor):.4f}"
        dha_angle = f"{np.degrees(bond_angle(donor, hydrogen, acceptor)):.2f}"

    row = {"model": model_label(structure)}
    row.update(atom_fields("donor", donor))
    row.update(atom_fields("hydrogen", hydrogen))
    row.update(atom_fields("acceptor", acceptor))
    row.update({
        "donor_acceptor_distance_A": f"{distance(donor, acceptor):.4f}",
        "hydrogen_acceptor_distance_A": hydrogen_acceptor_distance,
        "donor_hydrogen_acceptor_angle_deg": dha_angle,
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
    return row


def structure_counts(structure) -> dict[str, int]:
    """Atom, bond and residue counts."""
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
    """Score each H-bond and delete pseudobonds above the cutoff. Returns (rows, summary)."""
    # Find H-bonds with the same settings as the hbonds command.
    if relaxed_criteria:
        dist_slop, angle_slop = rec_dist_slop, rec_angle_slop
    else:
        dist_slop, angle_slop = 0.0, 0.0
    donor_acceptor_pairs = find_hbonds(
        session, [structure], inter_model=False, intra_model=True, inter_submodel=False,
        status=True, dist_slop=dist_slop, angle_slop=angle_slop,
    )
    if not include_intraresidue:
        donor_acceptor_pairs = [(donor, acceptor) for donor, acceptor in donor_acceptor_pairs
                                if donor.residue is not acceptor.residue]

    # Score each H-bond.
    pseudobonds_by_atoms = hbond_pseudobonds_by_atoms(structure)
    rows = []
    used_keys = set()
    retained_keys = set()
    for donor, acceptor in donor_acceptor_pairs:
        hydrogen = choose_hydrogen(structure, donor, acceptor, pseudobonds_by_atoms)
        energy, note = mayo_energy(donor, hydrogen, acceptor)
        retained = energy is not None and energy < cutoff

        key = find_pseudobond_key(structure, donor, hydrogen, acceptor, pseudobonds_by_atoms)
        if key is not None:
            used_keys.add(key)
            if retained:
                retained_keys.add(key)

        rows.append(hbond_row(structure, donor, hydrogen, acceptor, energy, note, retained,
                              relaxed_criteria))

    # Delete pseudobonds of weak H-bonds.
    pseudobonds_to_delete = []
    for key in sorted(used_keys - retained_keys):
        pseudobonds_to_delete.extend(pseudobonds_by_atoms[key])

    counts_before = structure_counts(structure)
    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    for pseudobond in pseudobonds_to_delete:
        group.delete_pseudobond(pseudobond)
    counts_after = structure_counts(structure)
    if counts_before != counts_after:
        raise RuntimeError(
            f"Removing H-bond pseudobonds changed the structure: {counts_before} -> {counts_after}"
        )

    rows.sort(key=lambda row: (
        str(row["model"]),
        str(row["donor_chain"]), residue_sort_value(row["donor_residue_number"]),
        str(row["donor_atom_name"]),
        str(row["acceptor_chain"]), residue_sort_value(row["acceptor_residue_number"]),
        str(row["acceptor_atom_name"]),
    ))
    pseudobonds_before = sum(len(found) for found in pseudobonds_by_atoms.values())
    with_energy = [row for row in rows if row["mayo_energy_kcal_mol"]]
    summary = {
        "cutoff_kcal_mol": cutoff,
        "candidates": len(rows),
        "retained": sum(1 for row in rows if row["retained"]),
        "excluded_by_energy": sum(1 for row in with_energy if not row["retained"]),
        "energy_not_computed": len(rows) - len(with_energy),
        "pseudobonds_before": pseudobonds_before,
        "pseudobonds_removed": len(pseudobonds_to_delete),
        "pseudobonds_after": pseudobonds_before - len(pseudobonds_to_delete),
        "pseudobonds_without_candidate": len(set(pseudobonds_by_atoms) - used_keys),
    }
    return rows, summary


# Inspection

def chain_class(polymer_types: set[int]) -> str:
    """Chain type, e.g. "protein"."""
    if polymer_types == {Residue.PT_AMINO}:
        return "protein"
    if polymer_types == {Residue.PT_NUCLEIC}:
        return "nucleic acid"
    if polymer_types:
        return "mixed polymer"
    return "non-polymer"


def component_class(residue) -> str:
    """"ion", "ligand" or "non-polymer"."""
    categories = {atom.structure_category for atom in residue.atoms}
    if "ions" in categories:
        return "ion"
    if "ligand" in categories:
        return "ligand"
    return "non-polymer"


def preview(items: list[str], limit: int = 8) -> str:
    """First few items, comma-separated."""
    text = ", ".join(items[:limit])
    if len(items) > limit:
        text += " ..."
    return text


def describe_chains(structure, polymer, others, waters) -> list[dict]:
    """One summary per chain."""
    descriptions = {}
    for chain in structure.chains:
        descriptions[display_chain_id(chain.chain_id)] = str(getattr(chain, "description", "")
                                                             or "")

    def in_chain(residues, chain_id):
        return [r for r in residues if display_chain_id(r.chain_id) == chain_id]

    all_residues = list(structure.residues)
    chains = []
    for chain_id in sorted({display_chain_id(r.chain_id) for r in all_residues}):
        chain_polymer = in_chain(polymer, chain_id)
        chains.append({
            "chain_id": chain_id,
            "class": chain_class({r.polymer_type for r in chain_polymer}),
            "polymer_residues": len(chain_polymer),
            "nonpolymer_residues": len(in_chain(others, chain_id)),
            "water_residues": len(in_chain(waters, chain_id)),
            "atoms": sum(len(r.atoms) for r in in_chain(all_residues, chain_id)),
            "description": descriptions.get(chain_id, ""),
        })
    return chains


def describe_components(others) -> list[dict]:
    """One summary per ligand or ion."""
    components = []
    for residue in others:
        components.append({
            "id": residue_id(residue),
            "chain_id": display_chain_id(residue.chain_id),
            "residue_name": residue.name,
            "residue_number": residue.number,
            "insertion_code": insertion_code(residue),
            "class": component_class(residue),
            "atoms": len(residue.atoms),
        })
    components.sort(key=lambda item: (str(item["chain_id"]),
                                      residue_sort_value(item["residue_number"]),
                                      str(item["residue_name"])))
    return components


def structure_warnings(structure, polymer) -> list[str]:
    """Problems to show before curation."""
    warnings = []

    alternates = sorted({residue_id(atom.residue) for atom in structure.atoms
                         if getattr(atom, "num_alt_locs", 0) > 1})
    if alternates:
        warnings.append(f"Alternate locations occur in {len(alternates)} residue(s): "
                        f"{preview(alternates)}")

    missing_heavy = []
    for residue in polymer:
        try:
            if residue.is_missing_heavy_template_atoms():
                missing_heavy.append(residue_id(residue))
        except RuntimeError:
            pass
    if missing_heavy:
        warnings.append(f"Missing heavy atoms detected in {len(missing_heavy)} residue(s): "
                        f"{preview(missing_heavy)}")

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
    return warnings


def inspect_atomic_structure(structure: AtomicStructure) -> dict[str, object]:
    """Summary of one model."""
    residues = list(structure.residues)
    polymer = [r for r in residues if r.polymer_type != Residue.PT_NONE]
    non_polymer = [r for r in residues if r.polymer_type == Residue.PT_NONE]
    waters = [r for r in non_polymer if is_water(r)]
    others = [r for r in non_polymer if not is_water(r)]

    return {
        "model_id": model_label(structure),
        "name": structure.name,
        "atoms": len(structure.atoms),
        "residues": len(residues),
        "covalent_bonds": len(structure.bonds),
        "chains": describe_chains(structure, polymer, others, waters),
        "components": describe_components(others),
        "waters": {"residues": len(waters), "atoms": sum(len(r.atoms) for r in waters)},
        "warnings": structure_warnings(structure, polymer),
    }


def inspection_manifest(input_path: Path, structures) -> dict[str, object]:
    """Summary of every model in the file."""
    models = [inspect_atomic_structure(structure) for structure in structures]
    if len(models) > 1:
        for model in models:
            model["warnings"].insert(
                0, f"The file contains {len(models)} atomic models; select one explicitly.")
    return {"schema_version": 1, "input_path": str(input_path), "models": models}


# Report

def readable_name(name: str) -> str:
    """"exported_atoms" -> "Exported atoms"."""
    return name.replace("_", " ").capitalize()


def format_curation_report(report: dict[str, object]) -> str:
    """The text of the curation report."""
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
    ]

    lines += ["", "Warnings", "--------"]
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("- none")

    lines += [
        "",
        "Removed",
        "-------",
        f"- Polymer residues: {removed.get('polymer_residues', 0)}",
        "- Components: " + (", ".join(removed.get("components", [])) or "none"),
        f"- Solvent residues: {removed.get('solvent_residues', 0)}",
        f"- Solvent atoms: {removed.get('solvent_atoms', 0)}",
    ]

    lines += ["", "Counts", "------"]
    for name, value in report["counts"].items():
        lines.append(f"- {readable_name(name)}: {value}")

    disulfides = report.get("disulfides")
    if disulfides is not None:
        lines += [
            "", "Disulfide bonds", "---------------",
            f"- In model: {len(disulfides['bonds'])} "
            f"({disulfides['in_input']} listed in input _struct_conn, "
            f"{disulfides['not_in_input']} not listed)",
        ]
        for pair in disulfides["bonds"]:
            lines.append(f"  - {pair}")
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

    lines += ["", "Output files", "------------"]
    for name, value in report["outputs"].items():
        lines.append(f"- {readable_name(name)}: {value}")
    lines.append("")
    return "\n".join(lines)


# Curation

def curate_model(structure: AtomicStructure, job: dict) -> dict[str, object]:
    """Delete unselected chains and ligands; return what was removed."""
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
        elif is_water(residue):
            pass  # handled by "delete solvent"
        elif residue_id(residue) not in kept_components:
            removed["components"].append(residue_id(residue))
            to_remove.append(residue)

    for residue in to_remove:
        structure.delete_residue(residue)
    if len(structure.atoms) == 0:
        raise RuntimeError("Curation removed every atom from the selected model.")
    return removed


def select_model(session, structures, model_number: int):
    """Keep one model and close the others."""
    if not 1 <= model_number <= len(structures):
        raise RuntimeError(
            f"Model {model_number} is unavailable; found {len(structures)} model(s).")
    structure = structures[model_number - 1]
    others = [item for item in structures if item is not structure]
    if others:
        session.models.close(others)
    return structure


def remove_unselected(session, structure, job: dict) -> dict[str, object]:
    """Remove unselected chains and ligands, and solvent if asked."""
    removed = curate_model(structure, job)
    if job.get("delete_solvent", False):
        atoms_before_solvent = len(structure.atoms)
        residues_before_solvent = len(structure.residues)
        run(session, "delete solvent")
        removed["solvent_residues"] = residues_before_solvent - len(structure.residues)
        removed["solvent_atoms"] = atoms_before_solvent - len(structure.atoms)
    return removed


def add_hydrogens_and_hbonds(session, structure, job: dict):
    """Add hydrogens, find H-bonds and filter them by energy."""
    model_spec = "#" + model_label(structure)
    run(session, f"addh {model_spec}")

    relax = "true" if job["relaxed_hbonds"] else "false"
    intra_residue = "true" if job["include_intraresidue"] else "false"
    run(session, f"hbonds {model_spec} interModel false interSubmodel false relax {relax} "
                 f"intraRes {intra_residue} makePseudobonds true")

    return filter_hbonds_by_mayo_energy(
        session,
        structure,
        relaxed_criteria=bool(job["relaxed_hbonds"]),
        include_intraresidue=bool(job["include_intraresidue"]),
        cutoff=float(job.get("hbond_energy_cutoff", MAYO_ENERGY_CUTOFF_KCAL)),
    )


def save_structure_and_session(session, structure, structure_path: Path,
                               session_path: Path) -> None:
    """Save the cleaned mmCIF and the ChimeraX session."""
    model_spec = "#" + model_label(structure)
    run(session, f"hide {model_spec} cartoons")
    run(session, f"show {model_spec} atoms")
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    run(session, f"save {command_path(structure_path)} format mmcif")
    run(session, f"save {command_path(session_path)}")


def collect_warnings(session, job: dict, model_number: int, unknown_orders: int,
                     disulfides: dict, energy_filter: dict) -> list[str]:
    """Warnings for the report."""
    warnings = []
    inspected_models = job.get("inspection", {}).get("models", [])
    if model_number <= len(inspected_models):
        warnings.extend(inspected_models[model_number - 1].get("warnings", []))

    new_warnings = []
    if unknown_orders:
        new_warnings.append(
            f"{unknown_orders} covalent bond(s) have unknown bond order. Annotations use input "
            "component templates and a single-bond rule for hydrogens; inter-residue bonds and "
            "unmatched heavy-atom bonds remain unknown.")
    if disulfides["input_not_bonded"]:
        new_warnings.append(
            f"{disulfides['input_not_bonded']} disulfide(s) listed in the input's _struct_conn "
            "are not bonded in the model.")
    if disulfides["not_in_input"]:
        new_warnings.append(
            f"{disulfides['not_in_input']} S-S bond(s) in the model are not listed as disulfides "
            "in the input's _struct_conn (disulfide_in_input = no).")
    if energy_filter["energy_not_computed"]:
        new_warnings.append(
            f"{energy_filter['energy_not_computed']} H-bond(s) have no Mayo energy (see "
            "energy_note in the H-bond CSV) and were not retained.")
    if energy_filter["pseudobonds_without_candidate"]:
        new_warnings.append(
            f"{energy_filter['pseudobonds_without_candidate']} ChimeraX H-bond pseudobond(s) "
            "had no matching candidate and were left unfiltered.")

    for warning in new_warnings:
        session.logger.warning(warning)
    return warnings + new_warnings


def curate(session, structures, job: dict, input_path: Path) -> None:
    """Run a curate job."""
    model_number = int(job["model_number"])
    structure = select_model(session, structures, model_number)
    output = {
        "structure": Path(job["structure_output"]),
        "session": Path(job["session_output"]),
        "atom": Path(job["atom_output"]),
        "covalent": Path(job["covalent_output"]),
        "hydrogen": Path(job["hydrogen_output"]),
        "report": Path(job["report_output"]),
    }

    input_atoms = len(structure.atoms)
    input_residues = len(structure.residues)
    removed = remove_unselected(session, structure, job)
    atoms_before_hydrogenation = len(structure.atoms)
    hbond_rows, energy_filter = add_hydrogens_and_hbonds(session, structure, job)
    save_structure_and_session(session, structure, output["structure"], output["session"])

    # Tables
    atom_count = export_atoms([structure], output["atom"])
    disulfide_records, symmetry_disulfides = read_disulfide_records(input_path)
    bond_definitions = read_bond_definitions(input_path)
    covalent_count, unknown_orders = export_covalent_bonds(
        [structure], output["covalent"], bond_definitions, disulfide_records)
    disulfides = disulfide_summary(structure, disulfide_records)
    disulfides["symmetry_records"] = symmetry_disulfides
    write_csv(output["hydrogen"], HYDROGEN_COLUMNS, hbond_rows)
    without_hydrogen = sum(1 for row in hbond_rows if not row["hydrogen_atom_name"])

    # Report
    warnings = collect_warnings(session, job, model_number, unknown_orders, disulfides,
                                energy_filter)
    if "final_outputs" in job:
        output_files = job["final_outputs"]
    else:
        output_files = {
            "cleaned_structure": str(output["structure"]),
            "chimerax_session": str(output["session"]),
            "atoms": str(output["atom"]),
            "covalent_bonds": str(output["covalent"]),
            "hydrogen_bonds": str(output["hydrogen"]),
            "curation_report": str(output["report"]),
        }
    report = {
        "schema_version": 1,
        "input_path": str(input_path),
        "input_source": job.get("input_source", str(input_path)),
        "selected_model": model_number,
        "selected_model_id": model_label(structure),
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
            "input_atoms": input_atoms,
            "input_residues": input_residues,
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
        "outputs": output_files,
    }
    output["report"].parent.mkdir(parents=True, exist_ok=True)
    output["report"].write_text(format_curation_report(report), encoding="utf-8")

    session.logger.info(
        f"Pipeline complete for {input_path}: {atom_count} atoms, {covalent_count} covalent "
        f"bonds, {len(hbond_rows)} hydrogen bonds ({energy_filter['retained']} retained by "
        f"Mayo energy < {energy_filter['cutoff_kcal_mol']} kcal/mol), {without_hydrogen} "
        "without an explicit donor hydrogen."
    )


def main(session) -> None:
    """Read the job file and run it."""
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
        manifest = inspection_manifest(input_path, structures)
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        session.logger.info(f"Wrote structure inspection to {output_path}")
    elif action == "curate":
        curate(session, structures, job, input_path)
    else:
        raise RuntimeError(f"Unsupported worker action: {action}")


# ChimeraX defines session when it runs this script.
if "session" in globals():
    main(session)  # noqa: F821
