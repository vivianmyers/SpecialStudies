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

### Options: the whole curation in one command

Every choice can be given on the command line. Anything left out is asked at the
terminal as before; without a terminal (a script or batch job), a missing choice
stops the run with a message naming the option to add.

```bash
python3 run_pipeline.py 7HVP --chains all --components none --delete-solvent --yes --no-open
python3 run_pipeline.py cif/1HVR.cif --chains A,B --components none --keep-solvent \
    --hbond-cutoff -0.6 --overwrite --yes
```

| Option | Meaning |
|---|---|
| `--model N` | Model to curate (default 1; required when the file has several and there is no terminal) |
| `--chains A,B` or `all` | Polymer chains to keep |
| `--components ID,ID` or `none` | Non-polymer components to keep, IDs as the inspection lists them (`chain:number:name`) |
| `--delete-solvent` / `--keep-solvent` | Delete or keep all waters |
| `--hbond-cutoff KCAL` | Keep H-bonds with Mayo energy below this (default -1.0 kcal/mol) |
| `--overwrite` | Replace existing output for this structure without asking |
| `-y`, `--yes` | Skip the final "Continue?" question |
| `--open` / `--no-open` | Open, or don't, the session in ChimeraX afterwards (default: ask at a terminal, otherwise don't) |

After an interactive run, the pipeline prints the one-line command that repeats
the same choices without prompts. `python3 run_pipeline.py --help` lists all
options.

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
- `annotation_source`: `input_chem_comp_bond`, `hydrogen_single_bond_rule`,
  `disulfide_single_bond_rule`, or `unknown`.
- `is_disulfide`: `yes` or `no`.
- `disulfide_in_input`: `yes`, `no`, or blank (not a disulfide).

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

**Disulfides.** `is_disulfide` is `yes` for a covalent bond between two sulfur
atoms in different residues (normally Cys SG--SG). Such bonds get
`bond_order` `single`, `is_aromatic` `no`, and `annotation_source`
`disulfide_single_bond_rule`. `disulfide_in_input` cross-checks each one
against the disulfide (`disulf`) records in the original input's `_struct_conn`
table: `yes` if deposited, `no` if the S--S bond exists in the model but is not
listed; it is blank for other bonds. The curation report lists every disulfide
pair and warns about S--S bonds not in the input and about deposited
disulfides whose atoms are both present but unbonded. Disulfides to a
crystallographic symmetry mate are counted in the report but cannot appear in
the model.

Annotations are stored in the CSV only. They do not change atoms, connectivity,
the saved mmCIF, or the ChimeraX session's bond display. Run the pipeline as usual
to generate them; there are no new prompts or options.

## Pipeline order

```text
PDB mmCIF -> inspect -> select model/chains/components/solvent handling -> remove
unselected material -> optionally delete all solvent -> add hydrogens -> create
ChimeraX H-bond pseudobonds -> keep only H-bonds with Mayo energy < -1.0 kcal/mol
-> export and report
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

### H-bond energy filter (Mayo)

Every H-bond ChimeraX finds is scored with the Mayo hydrogen-bond energy
(Dahiyat, Gordon & Mayo 1997), implemented as in KGS (`kgs_prepare.py`), the
form used by Kinematic Flexibility Analysis:

```text
E = D0 [5 (R0/R)^12 - 6 (R0/R)^10] F        D0 = 8.0 kcal/mol, R0 = 2.8 A
R = donor-acceptor distance

sp3 donor, sp3 acceptor:  F = cos^2(theta) cos^2(psi - 109.5)
sp3 donor, sp2 acceptor:  F = cos^2(theta) cos^2(psi)
sp2 donor, sp3 acceptor:  F = cos^4(theta)
sp2 donor, sp2 acceptor:  F = cos^2(theta) cos^2(max(phi, psi))
```

theta is the D-H...A angle, psi the H...A-base angle (base = the first heavy
atom bonded to the acceptor), and phi the angle between the normals of the
donor and acceptor-base sp2 planes (its supplement if under 90 degrees). sp2/sp3
comes from ChimeraX's IDATM atom types, with the same table as KGS. As in KGS,
the energy is undefined outside 2.5 <= R <= 3.9 A, for D-H...A < 90 degrees, and
for an sp3 donor to sp2 acceptor with H...A-base < 90 degrees.

**Only H-bonds with energy below -1.0 kcal/mol are retained.** That is the
default cutoff in KGS and the value used in Kinematic Flexibility Analysis.
KINARI also uses the Mayo function but leaves the cutoff to the user. To change
it, edit `MAYO_ENERGY_CUTOFF_KCAL` in `chimerax_pipeline_worker.py`. The
pseudobonds of other H-bonds are deleted before the session is saved, so the
`.cxs` session shows only retained H-bonds. Atoms, covalent bonds, and residues
are checked to be unchanged.

`*_hydrogen_bonds.csv` still lists every H-bond ChimeraX found, with
`mayo_energy_kcal_mol`, `retained`, `donor_hybridization`,
`acceptor_hybridization`, `acceptor_base_atom`, and `energy_note` (why an
energy could not be computed: no explicit hydrogen, unsupported atom type, or
geometry outside the function's range; these H-bonds are not retained). The
curation report has a "Hydrogen-bond energy filter" section with the counts.

Checks: `tests/test_mayo_energy.py` (ChimeraX Python, mock atoms) and
`tests/chimerax_mayo_integration.py` (real ChimeraX run on 1HVR).

Disulfide checks: `tests/test_disulfides.py` (ChimeraX Python) and
`tests/chimerax_disulfide_integration.py` (real ChimeraX run; with `1LYZ` it
checks lysozyme's four disulfides).

## Citations

- Meng EC, Goddard TD, Pettersen EF, et al. UCSF ChimeraX: Tools for structure
  building and analysis. *Protein Science*. 2023;32(11):e4792.
- Berman HM, Westbrook J, Feng Z, et al. The Protein Data Bank. *Nucleic Acids
  Research*. 2000;28:235-242. https://doi.org/10.1093/nar/28.1.235
- Dahiyat BI, Gordon DB, Mayo SL. Automated design of the surface positions of
  protein helices. *Protein Science*. 1997;6:1333-1337.
- Kinematic Flexibility Analysis: Hydrogen Bonding Patterns Impart a Spatial
  Hierarchy of Protein Motion. arXiv:1802.08683 (Mayo potential with a
  -1 kcal/mol cutoff).
- KGS (Kino-Geometric Sampling), https://github.com/ExcitedStates/KGS: Mayo
  energy implementation and -1.0 kcal/mol default in `scripts/kgs_prepare.py`.
