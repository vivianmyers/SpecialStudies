# Protein data-curation pipeline


## Requirements

- Python 3.10 +
- UCSF ChimeraX 1.12 (from `/Applications` on macOS)

## Run the pipeline

```bash
python3 run_pipeline.py cif/7HVP.cif   # a local mmCIF file
python3 run_pipeline.py 7HVP           # or a PDB ID, downloaded from RCSB
```

### Options

Every choice can be given on the command line. 
Every choice can be given on the command line. 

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

`python3 run_pipeline.py --help` lists all options.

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

The text report records all selections, warnings, removed contents,
processing choices, and output counts, including the number of ChimeraX H-bond
pseudobonds. Missing residues or atoms are reported but are not repaired.

### Covalent bond annotations

`*_covalent_bonds.csv` includes:

- `bond_id`: the two stable atom identifiers.
- `bond_order`: `single`, `double`, `triple`, `aromatic`, `delocalized`, or `unknown`.
- `is_aromatic`: `yes`, `no`, or `unknown`, recorded separately from bond order.
- `annotation_source`: `input_chem_comp_bond`, `hydrogen_single_bond_rule`,
  `disulfide_single_bond_rule`, or `unknown`.
- `is_disulfide`: `yes` or `no`.
- `disulfide_in_input`: `yes`, `no`, or blank (not a disulfide).

Annotations are stored in the CSV only. They do not change atoms, connectivity,
the saved mmCIF, or the ChimeraX session's bond display.

### H bond annotations

`*_hydrogen_bonds.csv` has one row for every H-bond candidate ChimeraX finds. It includes:

- `donor_*`, `hydrogen_*`, `acceptor_*`: serial, chain, residue name, residue
  number, insertion code, atom name, and element of each atom. The
  `hydrogen_*` columns are blank if the donor has no explicit hydrogen.
- `donor_acceptor_distance_A`, `hydrogen_acceptor_distance_A`: distances in Å.
- `donor_hydrogen_acceptor_angle_deg`: the D–H···A angle in degrees.
- `same_residue`, `same_chain`, `involves_water`: `True` or `False`.
- `criteria`: `relaxed` or `strict`, the ChimeraX `hbonds` setting used to
  find the candidates.
- `donor_hybridization`, `acceptor_hybridization`: `sp2`, `sp3`, or blank
  (unsupported type).
- `acceptor_base_atom`: the atom bonded to the acceptor, used for the ψ angle.
- `mayo_energy_kcal_mol`: the Mayo energy, or blank if it could not be computed.
- `retained`: `True` if the energy is below the cutoff (default -1.0 kcal/mol),
  otherwise `False`.
- `energy_note`: why no energy was computed, e.g. `no explicit donor hydrogen`,
  `unsupported hybridization`, or `outside Mayo geometry`; blank otherwise.

Rejected H-bonds stay in the CSV with `retained = False`. 


## Pipeline order

```text
PDB mmCIF -> inspect -> select model/chains/components/solvent handling -> remove
unselected material -> optionally delete all solvent -> add hydrogens -> create
ChimeraX H-bond pseudobonds -> keep only H-bonds with Mayo energy < -1.0 kcal/mol
-> export and report
```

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
