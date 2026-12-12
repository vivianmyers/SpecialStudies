"""ChimeraX side of the curation pipeline.

How the two scripts fit together
--------------------------------
``run_pipeline.py`` runs in your normal Python. It asks for (or reads from
the command line) what to curate, writes those choices to a JSON "job" file,
and starts ChimeraX without a window:

    ChimeraX --nogui --exit --script "chimerax_pipeline_worker.py --job job.json"

ChimeraX then runs THIS file, which reads the job and does the structural
work with ChimeraX's own Python libraries. This file cannot be run with plain
Python, because it imports ``chimerax``.

A job has an ``action``:

* ``"inspect"``: open the input and write a JSON summary of its models,
  chains, ligands, waters and warnings (``inspection_output``). The launcher
  shows this to the user before asking what to keep.
* ``"curate"``: open the input and do the full curation (see ``curate``):

  1. keep one model, the selected polymer chains and ligands;
  2. optionally delete all solvent;
  3. add hydrogens (``addh``);
  4. find hydrogen bonds (``hbonds``) and keep only those whose Mayo energy
     is below the cutoff;
  5. save the cleaned mmCIF and ChimeraX session;
  6. write the atom, covalent-bond and hydrogen-bond CSV tables;
  7. write a plain-text curation report.

Keys of a "curate" job (all written by ``run_pipeline.curate_structure``):

  input_path            mmCIF file to open
  input_source          how the input was obtained, shown in the report
  model_number          1-based model to keep
  selected_chains       polymer chain IDs to keep, e.g. ["A", "B"]
  kept_components       ligand/ion IDs to keep, e.g. ["A:200:XK2"]
  delete_solvent        true to delete all waters
  relaxed_hbonds        use ChimeraX's relaxed H-bond criteria
  include_intraresidue  also find H-bonds inside one residue
  hbond_energy_cutoff   keep H-bonds with Mayo energy below this (kcal/mol)
  protonation           description of the protonation step, for the report
  inspection            the "inspect" result (its warnings go in the report)
  structure_output, session_output, atom_output, covalent_output,
  hydrogen_output, report_output
                        where to write each output file
  final_outputs         where the launcher will move the outputs (report only)
"""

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

# Columns of the three CSV tables, in order.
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


# ---------------------------------------------------------------------------
# Small helpers: names and IDs
# ---------------------------------------------------------------------------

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
    """Atom ID that does not depend on file order, e.g. "1:A:25:ASP:OD1:."

    Format: model:chain:residue number:residue name:atom name:alternate
    location ("." when there is none).
    """
    alt_loc = str(getattr(atom, "alt_loc", "")).strip() or "."
    return f"{model_label(structure)}:{residue_id(atom.residue)}:{atom.name}:{alt_loc}"


def residue_sort_value(value):
    """Sort key that puts numeric residue numbers in numeric order.

    Numbers sort before anything that is not a number.
    """
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


# ---------------------------------------------------------------------------
# Small helpers: atoms and geometry
# ---------------------------------------------------------------------------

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
    # Rounding can push the cosine just past +-1, which arccos rejects.
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.arccos(cosine))


def atom_fields(prefix: str, atom, name_field: str = "atom_name") -> dict[str, object]:
    """CSV columns that describe one atom, e.g. donor_serial, donor_chain, ...

    ``prefix`` starts each column name ("donor", "atom1", ...). ``name_field``
    is the column for the atom name ("atom_name" in the H-bond table, "name"
    in the covalent table). If ``atom`` is None every column is blank.
    """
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


# ---------------------------------------------------------------------------
# Small helpers: files
# ---------------------------------------------------------------------------

def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_cif_table(input_path: Path, table_name: str, fields: list[str]) -> list[list[str]]:
    """Read one table (e.g. "chem_comp_bond") from an mmCIF file.

    Returns one list of values per row, in the order of ``fields``; a field
    the file does not have comes back as "". Gzipped files are unpacked to a
    temporary file first.
    """
    if input_path.suffix.lower() == ".gz":
        with tempfile.TemporaryDirectory(prefix="cif_table_") as directory:
            unpacked = Path(directory) / "input.cif"
            with gzip.open(input_path, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target)
            return read_cif_table(unpacked, table_name, fields)

    rows = []
    for table in get_cif_tables(str(input_path), [table_name]):
        if table:  # an empty table means the file does not have it
            rows.extend(table.fields(fields, allow_missing_fields=True))
    return rows


def cif_value(value) -> str:
    """An mmCIF value with "?" and "." (which mean "missing") turned into ""."""
    value = str(value).strip()
    if value in {"?", "."}:
        return ""
    return value


# ---------------------------------------------------------------------------
# Atom table
# ---------------------------------------------------------------------------

def export_atoms(structures, output_path: Path) -> int:
    """Write one CSV row per atom; return the number of atoms written."""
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


# ---------------------------------------------------------------------------
# Covalent bonds: bond order from the input's component templates
# ---------------------------------------------------------------------------

# mmCIF bond-order codes in _chem_comp_bond.value_order.
BOND_ORDERS = {
    "sing": "single",
    "doub": "double",
    "trip": "triple",
    "arom": "aromatic",
    "delo": "delocalized",
}
AROMATIC_FLAGS = {"Y": "yes", "N": "no"}


def read_bond_definitions(input_path: Path) -> dict:
    """Bond orders from the input file's _chem_comp_bond table.

    That table lists every bond inside each residue type (component), e.g.
    ALA C-O double. Returns a dictionary:

        (residue name, frozenset of the two atom names) -> (order, aromatic)

    such as ("ALA", frozenset({"C", "O"})) -> ("double", "no").
    """
    fields = ["comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"]
    definitions = {}
    for component, name1, name2, order_code, aromatic_flag in read_cif_table(
        input_path, "chem_comp_bond", fields
    ):
        key = (component, frozenset((name1, name2)))
        order = BOND_ORDERS.get(order_code.lower(), "unknown")
        aromatic = AROMATIC_FLAGS.get(aromatic_flag.upper(), "unknown")
        annotation = (order, aromatic)
        # If the file lists the same bond twice with different orders, do not
        # pick one: mark it unknown.
        if key in definitions and definitions[key] != annotation:
            annotation = ("unknown", "unknown")
        definitions[key] = annotation
    return definitions


def covalent_annotation(atom1, atom2, definitions) -> dict[str, str]:
    """Bond order, aromaticity, and where that came from, for one bond.

    Bond orders are looked up, never guessed from bond lengths.
    """
    same_residue = atom1.residue is atom2.residue
    key = (atom1.residue.name, frozenset((atom1.name, atom2.name)))
    if same_residue and key in definitions:
        order, aromatic = definitions[key]
        source = "input_chem_comp_bond"
    elif is_hydrogen(atom1) or is_hydrogen(atom2):
        # Bonds to hydrogen are always single. This also covers hydrogens that
        # ChimeraX added, whose names may not match the template.
        order, aromatic, source = "single", "no", "hydrogen_single_bond_rule"
    else:
        order, aromatic, source = "unknown", "unknown", "unknown"
    return {"bond_order": order, "is_aromatic": aromatic, "annotation_source": source}


# ---------------------------------------------------------------------------
# Covalent bonds: disulfides
# ---------------------------------------------------------------------------

def read_disulfide_records(input_path: Path) -> tuple[set[frozenset], int]:
    """Disulfide bonds listed in the input file's _struct_conn table.

    Returns ``(pairs, symmetry_records)``:

    * ``pairs`` is a set of disulfides. Each one is a frozenset of the two
      sulfur atoms, each atom written as (chain, residue number, insertion
      code, atom name), e.g. ("A", "6", "", "SG"). See ``disulfide_atom_key``.
    * ``symmetry_records`` counts disulfides to a copy of the molecule in the
      crystal (a "symmetry mate"). Their partner atom is not in the model, so
      they are counted but not returned.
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
            continue  # some other kind of connection

        # "1_555" (or blank) means the partner is in the deposited model itself.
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
    """(chain, residue number, insertion code, atom name), as in _struct_conn."""
    residue = atom.residue
    return (str(residue.chain_id).strip(), str(residue.number), insertion_code(residue),
            atom.name)


def is_disulfide(atom1, atom2) -> bool:
    """True for a covalent bond between two sulfur atoms in different residues."""
    both_sulfur = atom1.element.number == 16 and atom2.element.number == 16
    return both_sulfur and atom1.residue is not atom2.residue


def _disulfide_atom_position(atom):
    """Sort key: chain, then residue number, then the rest of the atom key."""
    return (display_chain_id(atom.residue.chain_id),
            residue_sort_value(atom.residue.number),
            disulfide_atom_key(atom))


def _disulfide_atom_label(atom) -> str:
    """e.g. "A:CYS6:SG"."""
    residue = atom.residue
    chain = display_chain_id(residue.chain_id)
    return f"{chain}:{residue.name}{residue.number}{insertion_code(residue)}:{atom.name}"


def disulfide_summary(structure, records: set[frozenset]) -> dict[str, object]:
    """The model's disulfide bonds, compared with the input's records.

    ``records`` comes from ``read_disulfide_records``. Returns:

    * ``bonds``: one label per disulfide, e.g. "A:CYS6:SG -- A:CYS127:SG",
      sorted by chain and residue number;
    * ``in_input``: disulfides in the model that the input lists;
    * ``not_in_input``: disulfides in the model that the input does not list;
    * ``input_not_bonded``: disulfides the input lists whose two atoms are
      both in the model but are not bonded to each other.
    """
    # Each disulfide as a pair of atoms, lower chain/residue first.
    bonded_pairs = []
    for bond in structure.bonds:
        if is_disulfide(*bond.atoms):
            pair = sorted(bond.atoms, key=_disulfide_atom_position)
            bonded_pairs.append(pair)
    bonded_pairs.sort(key=lambda pair: [_disulfide_atom_position(atom) for atom in pair])

    # The same disulfides written the way the input's records are.
    bonded_keys = set()
    for atom1, atom2 in bonded_pairs:
        bonded_keys.add(frozenset((disulfide_atom_key(atom1), disulfide_atom_key(atom2))))

    atoms_in_model = {disulfide_atom_key(atom) for atom in structure.atoms}
    input_not_bonded = 0
    for record in records - bonded_keys:  # deposited, but not bonded in the model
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


# ---------------------------------------------------------------------------
# Covalent bond table
# ---------------------------------------------------------------------------

def export_covalent_bonds(
    structures, output_path: Path, definitions, disulfides: set[frozenset] | None = None
) -> tuple[int, int]:
    """Write one CSV row per covalent bond.

    ``definitions`` comes from ``read_bond_definitions`` and ``disulfides``
    (optional) from ``read_disulfide_records``. Returns (number of bonds,
    number of bonds whose order is unknown).
    """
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
                # An S-S bond is a single bond.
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


# ---------------------------------------------------------------------------
# Hydrogen bonds: the Mayo energy
#
# Energy function from Dahiyat, Gordon & Mayo (1997) Protein Sci 6:1333-1337,
# implemented as in KGS's kgs_prepare.py (ExcitedStates/KGS), including its
# geometric limits, acceptor-base choice, plane normals, and default cutoff.
# ---------------------------------------------------------------------------

MAYO_D0_KCAL = 8.0  # well depth, kcal/mol
MAYO_R0_A = 2.8  # ideal donor-acceptor distance, Angstrom
MAYO_PSI0 = np.radians(109.5)  # ideal H-acceptor-base angle for sp3 acceptors
# H-bonds with energy below this are kept (KGS / Kinematic Flexibility
# Analysis default; KINARI leaves the cutoff to the user).
MAYO_ENERGY_CUTOFF_KCAL = -1.0

# sp3 / sp2 hybridization from ChimeraX's IDATM atom types (same table as KGS).
SP3_IDATM = {"C3", "N3+", "N3", "O3", "S3+", "S3", "P3+"}
SP2_IDATM = {"C2", "Car", "Cac", "N2+", "N2", "Npl", "Ng+", "Ntr", "O2", "O3-", "O2-", "S2"}


def hybridization(atom) -> int | None:
    """3 for an sp3 atom, 2 for sp2, None for anything else (e.g. sp1)."""
    idatm_type = getattr(atom, "idatm_type", "")
    if idatm_type in SP3_IDATM:
        return 3
    if idatm_type in SP2_IDATM:
        return 2
    return None


def neighbors_in_file_order(atom) -> list:
    """The atom's covalently bonded neighbors: heavy atoms first, then
    hydrogens, each in file (serial number) order. A fixed order makes the
    energy reproducible.
    """
    return sorted(atom.neighbors, key=lambda neighbor: (is_hydrogen(neighbor),
                                                        neighbor.serial_number))


def acceptor_base(acceptor):
    """The atom the acceptor is bonded to (its first heavy-atom neighbor),
    e.g. the C of a C=O acceptor. None if the acceptor has no neighbors.
    """
    neighbors = neighbors_in_file_order(acceptor)
    if not neighbors:
        return None
    return neighbors[0]


def unit_normal(origin, point1, point2) -> np.ndarray:
    """Unit vector perpendicular to the plane through three points."""
    normal = np.cross(point1 - origin, point2 - origin)
    return normal / np.linalg.norm(normal)


def sp2_plane_normal(center, acceptor=None, hydrogen=None) -> np.ndarray | None:
    """Normal of the plane of an sp2 atom and its neighbors (KGS's rule).

    * 3 or more neighbors: the plane through the first three neighbors.
    * 2 neighbors: the plane through the atom and its two neighbors.
    * 1 neighbor (only used for the acceptor base): the plane through the
      acceptor, the base (``center``) and the donor hydrogen.
    Returns None if no plane can be defined.
    """
    neighbor_coords = [coordinates(neighbor) for neighbor in neighbors_in_file_order(center)]
    if len(neighbor_coords) >= 3:
        return unit_normal(neighbor_coords[0], neighbor_coords[1], neighbor_coords[2])
    if len(neighbor_coords) == 2:
        return unit_normal(coordinates(center), neighbor_coords[1], neighbor_coords[0])
    if acceptor is not None:
        return unit_normal(coordinates(acceptor), coordinates(center), coordinates(hydrogen))
    return None


def mayo_energy(donor, hydrogen, acceptor) -> tuple[float | None, str]:
    """Mayo H-bond energy in kcal/mol (more negative = stronger).

    Returns ``(energy, "")``, or ``(None, reason)`` when the energy cannot be
    computed (the reason ends up in the CSV's energy_note column).

        E = D0 [5 (R0/R)^12 - 6 (R0/R)^10] F

    R is the donor-acceptor distance and F an angular term that depends on
    whether the donor and acceptor are sp2 or sp3:

        sp3 donor, sp3 acceptor: cos^2(theta) cos^2(psi - 109.5)
        sp3 donor, sp2 acceptor: cos^2(theta) cos^2(psi)
        sp2 donor, sp3 acceptor: cos^4(theta)
        sp2 donor, sp2 acceptor: cos^2(theta) cos^2(max(phi, psi))
    """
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

    r = distance(donor, acceptor)               # donor ... acceptor distance
    theta = bond_angle(donor, hydrogen, acceptor)  # angle at the hydrogen
    psi = bond_angle(hydrogen, acceptor, base)     # angle at the acceptor

    # Outside these limits the function is not defined (as in KGS).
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
    else:  # sp2 donor, sp2 acceptor
        donor_normal = sp2_plane_normal(donor)
        if donor_normal is None:
            return None, "sp2 donor plane undefined (fewer than 2 neighbors)"
        base_normal = sp2_plane_normal(base, acceptor, hydrogen)
        # phi: angle between the donor's plane and the acceptor base's plane.
        cosine = np.clip(np.dot(donor_normal, base_normal), -1.0, 1.0)
        phi = float(np.arccos(cosine))
        if phi < np.pi / 2:
            phi = np.pi - phi  # use the supplement, so phi is between 90 and 180 degrees
        angular_term = cos2_theta * np.cos(max(phi, psi)) ** 2

    return float(distance_term * angular_term), ""


# ---------------------------------------------------------------------------
# Hydrogen bonds: keep only those below the energy cutoff
#
# ChimeraX's "hbonds" command draws each H-bond it finds as a "pseudobond"
# (a dashed line that is not a real bond) in the model's "hydrogen bonds"
# group. The steps below score every H-bond and delete the pseudobonds of the
# weak ones, so the saved session only shows the H-bonds that were kept.
# ---------------------------------------------------------------------------

def atom_pair_key(structure, atom1, atom2) -> tuple[str, str]:
    """The two atoms' stable IDs, sorted, so the order of the atoms does not matter."""
    return tuple(sorted([stable_atom_id(structure, atom1), stable_atom_id(structure, atom2)]))


def hbond_pseudobonds_by_atoms(structure) -> dict[tuple[str, str], list]:
    """The model's H-bond pseudobonds, looked up by their two atoms.

    Returns {atom_pair_key of the two end atoms: [pseudobonds]}.
    """
    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    if group is None:
        return {}
    pseudobonds_by_atoms = {}
    for pseudobond in group.pseudobonds:
        key = atom_pair_key(structure, *pseudobond.atoms)
        pseudobonds_by_atoms.setdefault(key, []).append(pseudobond)
    return pseudobonds_by_atoms


def choose_hydrogen(structure, donor, acceptor, pseudobonds_by_atoms):
    """The donor hydrogen to use for this H-bond, or None if it has none.

    ChimeraX draws an H-bond from the donor's hydrogen when there is one; use
    that hydrogen. Otherwise use the donor hydrogen closest to the acceptor.
    """
    hydrogens = [atom for atom in neighbors_in_file_order(donor) if is_hydrogen(atom)]
    for hydrogen in hydrogens:
        if atom_pair_key(structure, hydrogen, acceptor) in pseudobonds_by_atoms:
            return hydrogen
    if not hydrogens:
        return None
    return min(hydrogens, key=lambda hydrogen: distance(hydrogen, acceptor))


def find_pseudobond_key(structure, donor, hydrogen, acceptor, pseudobonds_by_atoms):
    """Key of the pseudobond ChimeraX drew for this H-bond, or None.

    It is drawn from the hydrogen if there is one, otherwise from the donor.
    """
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
    """Atom, covalent-bond and residue counts, to check that nothing else changed."""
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
    """Score every H-bond with the Mayo energy; delete the weak ones' pseudobonds.

    An H-bond is kept when its energy is below ``cutoff``. Only pseudobonds
    are deleted; the function checks that atoms, covalent bonds and residues
    are unchanged.

    Returns ``(rows, summary)``: one CSV row per H-bond found (kept or not),
    and counts for the report.
    """
    # 1. Ask ChimeraX for the H-bonds, with the same settings as the "hbonds"
    #    command that drew them.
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

    # 2. Score each H-bond and note which pseudobond it belongs to.
    pseudobonds_by_atoms = hbond_pseudobonds_by_atoms(structure)
    rows = []
    used_keys = set()      # pseudobonds that belong to some H-bond
    retained_keys = set()  # pseudobonds that belong to a kept H-bond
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

    # 3. Delete a pseudobond only if none of the H-bonds drawn on it was kept.
    #    (Normally each pseudobond belongs to exactly one H-bond.)
    pseudobonds_to_delete = []
    for key in sorted(used_keys - retained_keys):
        pseudobonds_to_delete.extend(pseudobonds_by_atoms[key])

    counts_before = structure_counts(structure)
    group = structure.pseudobond_group("hydrogen bonds", create_type=None)
    for pseudobond in pseudobonds_to_delete:
        # PseudobondGroup has delete_pseudobond (singular) in ChimeraX 1.12.
        group.delete_pseudobond(pseudobond)
    counts_after = structure_counts(structure)
    if counts_before != counts_after:
        raise RuntimeError(
            f"Removing H-bond pseudobonds changed the structure: {counts_before} -> {counts_after}"
        )

    # 4. Sort the rows and count.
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


# ---------------------------------------------------------------------------
# Inspection: what the launcher shows before asking what to keep
# ---------------------------------------------------------------------------

def chain_class(polymer_types: set[int]) -> str:
    """"protein", "nucleic acid", "mixed polymer" or "non-polymer"."""
    if polymer_types == {Residue.PT_AMINO}:
        return "protein"
    if polymer_types == {Residue.PT_NUCLEIC}:
        return "nucleic acid"
    if polymer_types:
        return "mixed polymer"
    return "non-polymer"


def component_class(residue) -> str:
    """"ion", "ligand" or "non-polymer", from ChimeraX's structure categories."""
    categories = {atom.structure_category for atom in residue.atoms}
    if "ions" in categories:
        return "ion"
    if "ligand" in categories:
        return "ligand"
    return "non-polymer"


def preview(items: list[str], limit: int = 8) -> str:
    """The first few items, comma-separated, with "..." if there are more."""
    text = ", ".join(items[:limit])
    if len(items) > limit:
        text += " ..."
    return text


def describe_chains(structure, polymer, others, waters) -> list[dict]:
    """One summary per chain: its class and residue/atom counts."""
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
    """One summary per ligand/ion (non-polymer, non-water residue)."""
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
    """Problems worth showing before curation (nothing here is repaired)."""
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
            pass  # no template for this residue type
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
    """Summary of one model: chains, components, waters and warnings."""
    residues = list(structure.residues)
    polymer = [r for r in residues if r.polymer_type != Residue.PT_NONE]
    non_polymer = [r for r in residues if r.polymer_type == Residue.PT_NONE]
    waters = [r for r in non_polymer if is_water(r)]
    others = [r for r in non_polymer if not is_water(r)]  # ligands and ions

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
    """The "inspect" result: a summary of every model in the file."""
    models = [inspect_atomic_structure(structure) for structure in structures]
    if len(models) > 1:
        for model in models:
            model["warnings"].insert(
                0, f"The file contains {len(models)} atomic models; select one explicitly.")
    return {"schema_version": 1, "input_path": str(input_path), "models": models}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def readable_name(name: str) -> str:
    """"exported_atoms" -> "Exported atoms"."""
    return name.replace("_", " ").capitalize()


def format_curation_report(report: dict[str, object]) -> str:
    """The plain-text curation report, built from the ``report`` dictionary."""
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


# ---------------------------------------------------------------------------
# The curation job, step by step
# ---------------------------------------------------------------------------

def curate_model(structure: AtomicStructure, job: dict) -> dict[str, object]:
    """Delete unselected polymer chains and ligands/ions (waters are kept here).

    Returns what was removed, for the report.
    """
    selected_chains = set(job["selected_chains"])
    kept_components = set(job["kept_components"])
    removed = {"polymer_residues": 0, "components": [], "solvent_residues": 0,
               "solvent_atoms": 0}

    to_remove = []
    for residue in list(structure.residues):
        if residue.polymer_type != Residue.PT_NONE:  # part of a protein/nucleic chain
            if display_chain_id(residue.chain_id) not in selected_chains:
                removed["polymer_residues"] += 1
                to_remove.append(residue)
        elif is_water(residue):
            pass  # waters are handled by "delete solvent", if asked for
        elif residue_id(residue) not in kept_components:  # a ligand or ion
            removed["components"].append(residue_id(residue))
            to_remove.append(residue)

    for residue in to_remove:
        structure.delete_residue(residue)
    if len(structure.atoms) == 0:
        raise RuntimeError("Curation removed every atom from the selected model.")
    return removed


def select_model(session, structures, model_number: int):
    """Keep model number ``model_number`` (1-based) and close the others."""
    if not 1 <= model_number <= len(structures):
        raise RuntimeError(
            f"Model {model_number} is unavailable; found {len(structures)} model(s).")
    structure = structures[model_number - 1]
    others = [item for item in structures if item is not structure]
    if others:
        session.models.close(others)
    return structure


def remove_unselected(session, structure, job: dict) -> dict[str, object]:
    """Step 1-2: remove unselected chains/ligands, then all solvent if asked."""
    removed = curate_model(structure, job)
    if job.get("delete_solvent", False):
        atoms_before_solvent = len(structure.atoms)
        residues_before_solvent = len(structure.residues)
        run(session, "delete solvent")
        removed["solvent_residues"] = residues_before_solvent - len(structure.residues)
        removed["solvent_atoms"] = atoms_before_solvent - len(structure.atoms)
    return removed


def add_hydrogens_and_hbonds(session, structure, job: dict):
    """Steps 3-4: add hydrogens, find H-bonds, keep those below the cutoff.

    Returns ``(hbond_rows, energy_filter_summary)``.
    """
    model_spec = "#" + model_label(structure)  # e.g. "#1"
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
    """Step 5: save the cleaned mmCIF and the ChimeraX session (atoms shown)."""
    model_spec = "#" + model_label(structure)
    run(session, f"hide {model_spec} cartoons")
    run(session, f"show {model_spec} atoms")
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    run(session, f"save {command_path(structure_path)} format mmcif")
    run(session, f"save {command_path(session_path)}")


def collect_warnings(session, job: dict, model_number: int, unknown_orders: int,
                     disulfides: dict, energy_filter: dict) -> list[str]:
    """Warnings for the report: the inspection's, then any found during curation."""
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
    """Run a "curate" job (see the job keys at the top of this file)."""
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

    # Step 6: the three tables.
    atom_count = export_atoms([structure], output["atom"])
    disulfide_records, symmetry_disulfides = read_disulfide_records(input_path)
    bond_definitions = read_bond_definitions(input_path)
    covalent_count, unknown_orders = export_covalent_bonds(
        [structure], output["covalent"], bond_definitions, disulfide_records)
    disulfides = disulfide_summary(structure, disulfide_records)
    disulfides["symmetry_records"] = symmetry_disulfides
    write_csv(output["hydrogen"], HYDROGEN_COLUMNS, hbond_rows)
    without_hydrogen = sum(1 for row in hbond_rows if not row["hydrogen_atom_name"])

    # Step 7: the report.
    warnings = collect_warnings(session, job, model_number, unknown_orders, disulfides,
                                energy_filter)
    if "final_outputs" in job:
        output_files = job["final_outputs"]
    else:  # no launcher: report where the files were written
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
    """Read the job file named by --job, open the input, and run the job."""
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


# ChimeraX defines a variable called ``session`` when it runs this file as a
# script, so this starts the job. When tests import the file there is no
# ``session`` and nothing runs.
if "session" in globals():
    main(session)  # noqa: F821
