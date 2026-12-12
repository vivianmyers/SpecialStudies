#!/usr/bin/env python3
"""Command-line launcher for the protein curation pipeline.

Run it with normal Python:

    python3 run_pipeline.py 7HVP --chains all --components none --delete-solvent --yes

What happens
------------
1. Get the input: a local .cif/.mmcif file, or a 4-character PDB ID that is
   downloaded from RCSB into a temporary folder.
2. Ask ChimeraX to inspect it (job action "inspect") and show the user its
   models, chains, ligands, waters and warnings.
3. Decide what to keep: the model, polymer chains, ligands, and whether to
   delete waters. Each choice comes from a command-line option or, if the
   option was not given, from a question at the terminal.
4. Ask ChimeraX to curate the structure (job action "curate"), then move the
   six output files into pipeline_output/<name>/.

ChimeraX does the structural work in ``chimerax_pipeline_worker.py``. This
script talks to it by writing a JSON "job" file and running

    ChimeraX --nogui --exit --script "chimerax_pipeline_worker.py --job job.json"

The worker's docstring lists every key of a job.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import ssl
import subprocess
import sys
import tempfile
from typing import Any, NamedTuple
import urllib.error
import urllib.request


SUPPORTED_SUFFIXES = {".cif", ".mmcif"}
OUTPUT_ROOT = Path("pipeline_output")
PDB_ID = re.compile(r"[0-9][A-Za-z0-9]{3}")  # e.g. 7HVP: a digit, then 3 letters/digits
RCSB_MMCIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"


class OutputFile(NamedTuple):
    suffix: str        # end of the file name, e.g. "_atoms.csv" -> 7HVP_atoms.csv
    job_key: str       # job key that tells the worker where to write it
    report_name: str   # how the curation report lists it


# The six files every curation produces.
OUTPUTS = {
    "structure": OutputFile("_cleaned.cif", "structure_output", "cleaned_structure"),
    "session": OutputFile("_curated.cxs", "session_output", "chimerax_session"),
    "atoms": OutputFile("_atoms.csv", "atom_output", "atoms"),
    "covalent": OutputFile("_covalent_bonds.csv", "covalent_output", "covalent_bonds"),
    "hydrogen": OutputFile("_hydrogen_bonds.csv", "hydrogen_output", "hydrogen_bonds"),
    "report": OutputFile("_curation.txt", "report_output", "curation_report"),
}


# ---------------------------------------------------------------------------
# Input: a local mmCIF file or a PDB ID downloaded from RCSB
# ---------------------------------------------------------------------------

def input_stem(path: Path) -> str:
    """File name without extensions: "7HVP.cif" and "7HVP.cif.gz" -> "7HVP"."""
    name = path.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def validate_input(path: Path) -> Path:
    """Check that ``path`` is an existing .cif/.mmcif file (optionally .gz)."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Input file does not exist: {path}")
    name = resolved.name
    if resolved.suffix.lower() == ".gz":
        name = name[:-3]
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"Unsupported input type for {path}; expected: {allowed}")
    return resolved


def raise_download_error(pdb_id: str, status: int) -> None:
    """Turn an HTTP error status from RCSB into a readable error."""
    if status == 404:
        raise ValueError(f"PDB entry {pdb_id} was not found at RCSB.")
    raise RuntimeError(f"RCSB download of {pdb_id} failed: HTTP {status}.")


def download_pdb_entry(pdb_id: str, directory: Path) -> Path:
    """Download one entry's mmCIF from the RCSB PDB into ``directory``."""
    pdb_id = pdb_id.upper()
    url = RCSB_MMCIF_URL.format(pdb_id=pdb_id)
    destination = directory / f"{pdb_id}.cif"
    print(f"Downloading {pdb_id} from {url} ...")

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            destination.write_bytes(response.read())
        return destination  # downloaded with Python
    except urllib.error.HTTPError as error:  # RCSB answered with an error
        raise_download_error(pdb_id, error.code)
    except urllib.error.URLError as error:  # could not talk to RCSB at all
        if not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise RuntimeError(
                f"Could not download {pdb_id} from RCSB ({error.reason}). Check your "
                "internet connection, or download the .cif yourself and pass its path."
            ) from error

    # Only reached after an SSL certificate error. python.org's macOS Python
    # has no CA certificates until its "Install Certificates.command" is run,
    # but the system curl uses the macOS keychain, so try curl instead.
    status = curl_download(url, destination, pdb_id)
    if status != 200:
        raise_download_error(pdb_id, status)
    return destination


def curl_download(url: str, destination: Path, pdb_id: str) -> int:
    """Download ``url`` with the system curl; return the HTTP status code."""
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError(
            f"Could not download {pdb_id}: Python has no SSL certificates. On macOS, run "
            "'Install Certificates.command' in your Python folder under Applications."
        )
    command = [
        curl, "--silent", "--show-error", "--location", "--max-time", "120",
        "--output", str(destination),
        "--write-out", "%{http_code}",  # print only the HTTP status code
        url,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Could not download {pdb_id} from RCSB with curl: {completed.stderr.strip()}"
        )
    return int(completed.stdout.strip() or 0)


def resolve_input(value: str, download_dir: Path) -> tuple[Path, str]:
    """Return ``(local mmCIF path, description for the report)``.

    An existing file is used as it is. Otherwise a 4-character PDB ID is
    downloaded from RCSB into ``download_dir`` (deleted after the run).
    """
    path = Path(value).expanduser()
    if path.exists() or not PDB_ID.fullmatch(value):
        resolved = validate_input(path)
        return resolved, str(resolved)

    downloaded = download_pdb_entry(value, download_dir)
    pdb_id = value.upper()
    return downloaded, f"RCSB PDB {pdb_id} ({RCSB_MMCIF_URL.format(pdb_id=pdb_id)})"


# ---------------------------------------------------------------------------
# ChimeraX
# ---------------------------------------------------------------------------

def find_chimerax() -> Path:
    """Path of the ChimeraX program; the first of these places that has it:

    1. the CHIMERAX environment variable;
    2. ChimeraX*.app in /Applications, then in ~/Applications;
    3. a ChimeraX or chimerax command on the PATH.
    """
    candidates = []
    if os.environ.get("CHIMERAX"):
        candidates.append(Path(os.environ["CHIMERAX"]).expanduser())
    for applications in (Path("/Applications"), Path.home() / "Applications"):
        found = applications.glob("ChimeraX*.app/Contents/MacOS/ChimeraX")
        # Reverse sorting tries ChimeraX.app first, then the newest ChimeraX-1.x.app.
        candidates.extend(sorted(found, reverse=True))
    for command_name in ("ChimeraX", "chimerax"):
        executable = shutil.which(command_name)
        if executable:
            candidates.append(Path(executable))

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise RuntimeError(
        "Could not find ChimeraX. Install it in /Applications or set the "
        "CHIMERAX environment variable to its executable."
    )


def run_chimerax(chimerax: Path, worker: Path, job: dict, directory: Path,
                 *, show_output: bool = False) -> None:
    """Run the worker script in ChimeraX (no window) on one job.

    The job is written to ``directory/job.json``. With ``show_output`` the
    ChimeraX log goes straight to the terminal; otherwise it is only shown
    if ChimeraX fails.
    """
    job_path = directory / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    script = shlex.join([str(worker), "--job", str(job_path)])
    command = [str(chimerax), "--nogui", "--exit", "--script", script]

    if show_output:
        completed = subprocess.run(command, check=False)
    else:
        completed = subprocess.run(command, check=False, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        if not show_output and completed.stdout:
            print(completed.stdout, file=sys.stderr, end="")
        raise RuntimeError(f"ChimeraX failed with exit code {completed.returncode}.")


def inspect_structure(input_path: Path, chimerax: Path, worker: Path) -> dict[str, Any]:
    """Run the "inspect" job and return its summary of the file's models."""
    with tempfile.TemporaryDirectory(prefix="curation_inspect_") as directory_name:
        directory = Path(directory_name)
        output_path = directory / "inspection.json"
        job = {
            "action": "inspect",
            "input_path": str(input_path),
            "inspection_output": str(output_path),
        }
        run_chimerax(chimerax, worker, job, directory)
        if not output_path.is_file():
            raise RuntimeError("ChimeraX did not create the inspection manifest.")
        return json.loads(output_path.read_text(encoding="utf-8"))


def curate_structure(*, input_path: Path, chimerax: Path, worker: Path,
                     inspection: dict[str, Any], model_number: int, chains: list[str],
                     components: list[str], delete_solvent: bool, hbond_cutoff: float,
                     destinations: dict[str, Path]) -> None:
    """Run the "curate" job, then move the six outputs to ``destinations``.

    ChimeraX writes into a temporary folder first, so a failed run never
    leaves half-replaced output behind.
    """
    with tempfile.TemporaryDirectory(prefix="curation_run_") as directory_name:
        directory = Path(directory_name)
        temporary_paths = {}
        for key, destination in destinations.items():
            temporary_paths[key] = directory / destination.name

        job = {
            "action": "curate",
            "input_path": str(input_path),
            "input_source": inspection.get("input_source", str(input_path)),
            "model_number": model_number,
            "selected_chains": chains,
            "kept_components": components,
            "delete_solvent": delete_solvent,
            "relaxed_hbonds": True,
            "include_intraresidue": True,
            "hbond_energy_cutoff": hbond_cutoff,
            "inspection": inspection,
            "protonation": "ChimeraX addh defaults",
            "final_outputs": {},
        }
        for key, output in OUTPUTS.items():
            job[output.job_key] = str(temporary_paths[key])  # where ChimeraX writes it
            job["final_outputs"][output.report_name] = str(destinations[key])

        run_chimerax(chimerax, worker, job, directory, show_output=True)

        missing = [str(path) for path in temporary_paths.values() if not path.is_file()]
        if missing:
            raise RuntimeError(
                "ChimeraX exited without creating expected output(s): " + ", ".join(missing))
        output_folder = destinations["report"].parent
        output_folder.mkdir(parents=True, exist_ok=True)
        for key, destination in destinations.items():
            os.replace(temporary_paths[key], destination)


def open_chimerax_gui(chimerax: Path, session_path: Path) -> None:
    """Open the finished ChimeraX session in a separate ChimeraX window."""
    subprocess.Popen([str(chimerax), str(session_path)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)  # keeps running after this script ends


# ---------------------------------------------------------------------------
# Showing the inspection
# ---------------------------------------------------------------------------

def render_table(headers: list[str], rows: list[list[object]]) -> str:
    """A plain-text table with left-aligned columns."""
    text_rows = [[str(value) for value in row] for row in rows]

    # Each column is as wide as its longest entry (header included).
    widths = [len(header) for header in headers]
    for row in text_rows:
        for column, value in enumerate(row):
            widths[column] = max(widths[column], len(value))

    def format_line(values):
        padded = [value.ljust(width) for value, width in zip(values, widths)]
        return "  ".join(padded)

    lines = [format_line(headers), format_line(["-" * width for width in widths])]
    for row in text_rows:
        lines.append(format_line(row))
    return "\n".join(lines)


def print_inspection(inspection: dict[str, Any], model: dict[str, Any], model_number: int) -> None:
    """Print one model's chains, components, waters and warnings."""
    print(f"\nInput: {inspection.get('input_source', inspection['input_path'])}")
    print(f"Model {model_number} of {len(inspection['models'])} "
          f"(ChimeraX model #{model['model_id']})")

    chain_rows = []
    for chain in model["chains"]:
        chain_rows.append([chain["chain_id"], chain["class"], chain["polymer_residues"],
                           chain["nonpolymer_residues"], chain["water_residues"],
                           chain["atoms"], chain.get("description", "")])
    print("\nChains")
    print(render_table(["CHAIN", "CLASS", "POLYMER", "OTHER", "WATER", "ATOMS", "DESCRIPTION"],
                       chain_rows))

    if model["components"]:
        component_rows = []
        for component in model["components"]:
            component_rows.append([component["id"], component["class"], component["atoms"]])
        print("\nNon-polymer components")
        print(render_table(["ID", "CLASS", "ATOMS"], component_rows))

    waters = model["waters"]
    print(f"\nWaters: {waters['residues']} residues, {waters['atoms']} atoms")
    if model.get("warnings"):
        print("\nWarnings")
        for warning in model["warnings"]:
            print(f"- {warning}")


# ---------------------------------------------------------------------------
# Choices: from command-line options, or asked at the terminal
# ---------------------------------------------------------------------------

def prompt_value(prompt: str, default: str = "", option: str = "") -> str:
    """Ask a question at the terminal and return the answer (or ``default``).

    Without a terminal (e.g. in a script), stop with a message naming the
    command-line ``option`` that would answer the question instead.
    """
    if not sys.stdin.isatty():
        raise ValueError(f"No terminal to ask \"{prompt}\"; pass {option} on the command line.")
    suffix = f" [{default}]" if default else ""
    answer = input(f"{prompt}{suffix}: ").strip()
    return answer or default


def confirm(prompt: str, option: str) -> bool:
    """Ask a yes/no question; anything but "y"/"yes" counts as no."""
    answer = prompt_value(prompt, "yes/no", option)
    return answer.lower() in {"y", "yes"}


def csv_values(value: str | None) -> list[str]:
    """Split "A, B,A" into ["A", "B"]: trimmed, no blanks, no repeats, order kept."""
    items = []
    for item in (value or "").split(","):
        item = item.strip()
        if item and item not in items:
            items.append(item)
    return items


def choose_model(inspection: dict[str, Any], requested: int | None) -> int:
    """The model to curate: from --model, or asked if the file has several."""
    count = len(inspection["models"])
    if requested is not None:
        model_number = requested
    elif count == 1:
        return 1
    else:
        answer = prompt_value("Select model", "1", "--model N")
        if not answer.isdigit():
            raise ValueError("Model selection must be a number.")
        model_number = int(answer)

    if not 1 <= model_number <= count:
        raise ValueError(f"Model {model_number} is unavailable; choose 1 through {count}.")
    return model_number


def choose_chains(model: dict[str, Any], chains_option: str | None) -> list[str]:
    """Polymer chains to keep: from --chains, or asked (default: all of them)."""
    polymer_chains = []
    for chain in model["chains"]:
        if chain["polymer_residues"] > 0:
            polymer_chains.append(chain["chain_id"])

    if chains_option is not None:
        answer = chains_option
    else:
        answer = prompt_value("Select polymer chains", ",".join(polymer_chains), "--chains")
    if answer.strip().lower() == "all":
        chains = polymer_chains
    else:
        chains = csv_values(answer)

    if not chains:
        raise ValueError("At least one polymer chain must be selected.")
    available = {chain["chain_id"] for chain in model["chains"]}
    unknown = [chain for chain in chains if chain not in available]
    if unknown:
        raise ValueError(f"Unknown chain ID(s): {', '.join(unknown)}. "
                         f"Available chains: {', '.join(sorted(available))}")
    without_polymer = [chain for chain in chains if chain not in polymer_chains]
    if without_polymer:
        raise ValueError("Chain selection must contain polymer chains; these have no "
                         f"polymer residues: {', '.join(without_polymer)}")
    return chains


def choose_components(model: dict[str, Any], components_option: str | None) -> list[str]:
    """Ligands/ions to keep: from --components, or asked (default: none)."""
    if components_option is not None:
        answer = components_option
    elif model["components"]:
        answer = prompt_value("Components to retain (comma-separated IDs, or none)", "none",
                              "--components")
    else:
        return []  # nothing to choose from, and no option to check

    if answer.strip().lower() == "none":
        return []
    components = csv_values(answer)
    available = {component["id"] for component in model["components"]}
    unknown = [component for component in components if component not in available]
    if unknown:
        raise ValueError("Unknown component ID(s): " + ", ".join(unknown))
    return components


def choose_solvent(model: dict[str, Any], delete_solvent_option: bool | None) -> bool:
    """Whether to delete all waters: from --delete-solvent/--keep-solvent, or asked."""
    water_count = int(model.get("waters", {}).get("residues", 0))
    if water_count == 0:
        return False  # no waters to delete

    if delete_solvent_option is not None:
        delete_solvent = delete_solvent_option
    else:
        answer = prompt_value("Delete all solvent molecules?", "yes/no",
                              "--delete-solvent or --keep-solvent").lower()
        if answer not in {"y", "yes", "n", "no"}:
            raise ValueError("Solvent choice must be yes or no.")
        delete_solvent = answer in {"y", "yes"}

    if delete_solvent:
        print("WARNING: ChimeraX will delete every residue classified as solvent "
              f"({water_count} deposited water residue(s) in this model). ")
    return delete_solvent


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and curate one PDB mmCIF structure with ChimeraX. Every choice "
                    "can be given as an option; any choice left out is asked at the terminal.",
        epilog="Example: python3 run_pipeline.py 7HVP --chains all --components none "
               "--delete-solvent --overwrite --yes --no-open")
    parser.add_argument(
        "input",
        help="A .cif or .mmcif file, or a 4-character PDB ID (e.g. 7HVP) to download from RCSB.")
    parser.add_argument("--model", type=int,
                        help="Model number to curate (default: 1; asked if the file has several).")
    parser.add_argument("--chains",
                        help="Polymer chains to keep, comma-separated (e.g. A,B), or 'all'.")
    parser.add_argument("--components",
                        help="Non-polymer components to keep, comma-separated IDs as the "
                             "inspection lists them (e.g. A:200:XK2), or 'none'.")

    # args.delete_solvent is True, False, or None (= ask).
    solvent = parser.add_mutually_exclusive_group()
    solvent.add_argument("--delete-solvent", dest="delete_solvent", action="store_true",
                         default=None, help="Delete all solvent (water) molecules.")
    solvent.add_argument("--keep-solvent", dest="delete_solvent", action="store_false",
                         help="Keep all solvent molecules.")

    parser.add_argument("--hbond-cutoff", type=float, default=-1.0, metavar="KCAL",
                        help="Keep H-bonds with Mayo energy below this, in kcal/mol "
                             "(default: -1.0).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing output for this structure without asking.")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Start curation without the final 'Continue?' question.")

    # args.open_session is True, False, or None (= ask, if there is a terminal).
    gui = parser.add_mutually_exclusive_group()
    gui.add_argument("--open", dest="open_session", action="store_true", default=None,
                     help="Open the curated session in the ChimeraX GUI when done.")
    gui.add_argument("--no-open", dest="open_session", action="store_false",
                     help="Do not open the session when done.")

    if argv is None:
        argv = sys.argv[1:]
    return parser.parse_args(argv)


def equivalent_command(input_value: str, model_number: int, chains: list[str],
                       components: list[str], delete_solvent: bool, cutoff: float) -> str:
    """The one-line command that repeats these choices without any questions."""
    words = [
        "python3", "run_pipeline.py", input_value,
        "--model", str(model_number),
        "--chains", ",".join(chains),
        "--components", ",".join(components) or "none",
        "--delete-solvent" if delete_solvent else "--keep-solvent",
        "--hbond-cutoff", str(cutoff),
        "--yes",
    ]
    return shlex.join(words)  # adds quotes where a shell needs them


def run_pipeline(args: argparse.Namespace, download_dir: Path) -> int:
    """Inspect, choose, curate and report. Returns the exit code (0 = success)."""
    chimerax = find_chimerax()
    input_path, input_source = resolve_input(args.input, download_dir)
    worker = Path(__file__).with_name("chimerax_pipeline_worker.py").resolve()
    if not worker.is_file():
        raise RuntimeError(f"Missing ChimeraX worker script: {worker}")

    # 1. Inspect the file and show it.
    inspection = inspect_structure(input_path, chimerax, worker)
    inspection["input_source"] = input_source
    model_number = choose_model(inspection, args.model)
    model = inspection["models"][model_number - 1]
    print_inspection(inspection, model, model_number)

    # 2. Decide what to keep.
    chains = choose_chains(model, args.chains)
    components = choose_components(model, args.components)
    delete_solvent = choose_solvent(model, args.delete_solvent)
    print("\nCuration selection")
    print(f"- Model: {model_number}")
    print(f"- Polymer chains: {', '.join(chains)}")
    print(f"- Non-polymer components: {', '.join(components) or 'none'}")
    print(f"- Solvent: {'delete all' if delete_solvent else 'keep all'}")
    print(f"- H-bonds kept: Mayo energy < {args.hbond_cutoff} kcal/mol")
    command = equivalent_command(args.input, model_number, chains, components,
                                 delete_solvent, args.hbond_cutoff)
    print("\nSame run without prompts:\n  " + command)

    # 3. Check before overwriting anything.
    stem = input_stem(input_path)
    output_folder = OUTPUT_ROOT.resolve() / stem
    destinations = {}
    for key, output in OUTPUTS.items():
        destinations[key] = output_folder / f"{stem}{output.suffix}"
    existing = [path for path in destinations.values() if path.exists()]
    if existing:
        print("\nExisting output will be replaced:")
        for path in existing:
            print(f"- {path}")
        if not args.overwrite and not confirm("Replace existing output?", "--overwrite"):
            print("Cancelled; no output was changed.")
            return 0
    if not args.yes and not confirm("Continue?", "--yes"):
        print("Cancelled; no output was changed.")
        return 0

    # 4. Curate.
    curate_structure(input_path=input_path, chimerax=chimerax, worker=worker,
                     inspection=inspection, model_number=model_number, chains=chains,
                     components=components, delete_solvent=delete_solvent,
                     hbond_cutoff=args.hbond_cutoff, destinations=destinations)
    print("\nCreated curated dataset:")
    for path in destinations.values():
        print(f"- {path}")

    # 5. Optionally open the result in ChimeraX.
    open_session = args.open_session
    if open_session is None:  # not given: ask, but only if someone can answer
        open_session = sys.stdin.isatty() and confirm("Open session in ChimeraX?", "--open")
    if open_session:
        try:
            open_chimerax_gui(chimerax, destinations["session"])
        except OSError as error:
            print(f"warning: could not open ChimeraX GUI: {error}", file=sys.stderr)
        else:
            print(f"Opened ChimeraX GUI with {destinations['session']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline; print errors instead of a traceback. Returns the exit code."""
    args = parse_args(argv)
    # A downloaded PDB entry is kept here only while the pipeline runs.
    download_dir = Path(tempfile.mkdtemp(prefix="pdb_download_"))
    try:
        return run_pipeline(args, download_dir)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
