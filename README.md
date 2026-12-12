# Protein data-curation pipeline


## Requirements

- Python 3.10 +
- UCSF ChimeraX 1.12 (from `/Applications` on macOS)

## Run the pipeline

```bash
python3 run_pipeline.py cif/7HVP.cif   # a local mmCIF file
python3 run_pipeline.py 7HVP           # or a PDB ID, downloaded from RCSB
```

A 4-character PDB ID is fetched from `https://files.rcsb.org/download/<ID>.cif`
with Python's standard library (no extra dependency), stored in a temporary
folder for the run, and deleted when the pipeline exits; nothing is added to
`cif/`. Outputs go to the same `pipeline_output/<ID>/` folder as a local file
would, and the curation report records the RCSB source. If a file with that
name exists in the current folder, the local file is used instead.

If Python cannot verify RCSB's SSL certificate (common with the python.org
installer on macOS, which ships without CA certificates), the download is
retried with the system `curl`, which uses the macOS keychain. Running
"Install Certificates.command" in your Python folder under Applications fixes
Python itself.

After the outputs are created, the user may open the
`.cxs` session in the ChimeraX GUI.

The pipeline uses these fixed defaults:

- Output directory: `pipeline_output/`

## Outputs

Each input receives its own directory under `pipeline_output/`:

```text
pipeline_output/7HVP/
├── 7HVP_cleaned.cif
├── 7HVP_curated.cxs
├── 7HVP_atoms.csv
├── 7HVP_covalent_bonds.csv
├── 7HVP_hydrogen_bonds.csv
└── 7HVP_curation.txt
```

The cleaned mmCIF and atom table contain the explicit hydrogen atoms added by
ChimeraX. Hydrogen bonds are noncovalent pseudobonds rather than mmCIF covalent
bonds: the ChimeraX session preserves them for visualization, and the hydrogen-
bond CSV exports their donor, hydrogen, acceptor, distance, angle, and criteria
for later analysis.

The plain-text report records all selections, warnings, removed contents,
processing choices, and output counts, including the number of ChimeraX H-bond
pseudobonds. Missing residues or atoms are reported but are not repaired.

### Covalent bond annotations

`*_covalent_bonds.csv` now includes:

- `bond_id`: the two stable atom identifiers, sorted so endpoint order does not matter.
- `bond_order`: `single`, `double`, `triple`, `aromatic`, `delocalized`, or `unknown`.
- `is_aromatic`: `yes`, `no`, or `unknown`, recorded separately from bond order.
- `annotation_source`: `input_chem_comp_bond`, `hydrogen_single_bond_rule`, or `unknown`.

For atoms in the same residue, the worker matches the residue name and atom names
to the original input's `_chem_comp_bond` table using ChimeraX's built-in CIF
reader. This adds no dependency or download. Existing bonds involving hydrogen
default to single if no template entry matches (including newly added hydrogens).

This is template annotation, not bond-order inference from coordinates or a
recalculation for the selected protonation state. Aromatic templates may contain
alternating single/double orders with the aromatic flag set on both. Missing or
unsupported orders remain `unknown`. Inter-residue bonds, including peptide links,
also remain `unknown` in this version; link definitions are not interpreted yet.
The terminal and curation report warn when orders are unknown. Files without a
`_chem_comp_bond` table still export, with unknown heavy-atom bond orders.

Annotations are stored in the CSV only. They do not change atoms, connectivity,
the saved mmCIF, or the ChimeraX session's bond display. Run the pipeline as usual
to generate them; there are no new prompts or options.

## Pipeline order

```text
PDB mmCIF -> inspect -> select model/chains/components/solvent handling -> remove
unselected material -> optionally delete all solvent -> add hydrogens -> create
ChimeraX H-bond pseudobonds -> export and report
```

## ChimeraX commands

The pipeline launches ChimeraX in noninteractive mode to inspect
the input and to perform the selected curation. The launcher
has this form:

```bash
"<ChimeraX executable>" --nogui --exit \
  --script "<project>/chimerax_pipeline_worker.py --job <temporary-job.json>"
```

### Adding hydrogens

After the selected model has been curated and any excluded chains,
components, or solvent molecules have been removed, the pipeline adds
hydrogen atoms with ChimeraX's standard protonation behavior. For model `#1`,
the exact ChimeraX command is:

```chimerax
addh #1
```

ChimeraX uses its default settings to determine protonation states and hydrogen placement from the
retained structure. Hydrogenation occurs before H-bond detection.

The added hydrogens become part of the curated atomic model. They are saved in
the `*_cleaned.cif` structure and `*_curated.cxs` session and are included in
the `*_atoms.csv` and `*_covalent_bonds.csv` tables. The curation report records
the atom count before hydrogenation and the final exported atom count.

### H-bonds

```chimerax
hbonds #1 interModel false interSubmodel false relax true intraRes true makePseudobonds true
```

Hydrogen bonds are identified after ChimeraX adds explicit hydrogen atoms. The pipeline uses ChimeraX's donor and acceptor typing and its recommended relaxed distance and angle tolerances. Only bonds within the selected model are considered; bonds between models or submodels are excluded. Intra-residue hydrogen bonds are included by default.

ChimeraX stores the detected H-bonds as noncovalent pseudobonds in the
`*_curated.cxs` session so they can be displayed in GUI. These are
not covalent bonds, so they are not written to the mmCIF bond table. The pipeline writes each
donor--acceptor pair to `*_hydrogen_bonds.csv`.

For each pair, the export records the donor, acceptor, and associated donor
hydrogen; the donor--acceptor and hydrogen--acceptor distances; and the
donor--hydrogen--acceptor angle. 

## Citations

- Meng EC, Goddard TD, Pettersen EF, et al. UCSF ChimeraX: Tools for structure
  building and analysis. *Protein Science*. 2023;32(11):e4792.
- Berman HM, Westbrook J, Feng Z, et al. The Protein Data Bank. *Nucleic Acids
  Research*. 2000;28:235-242. https://doi.org/10.1093/nar/28.1.235
