#!/usr/bin/env python3
"""CLI interface and pipeline manager/runner"""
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
from typing import Any
import urllib.error
import urllib.request


SUPPORTED_SUFFIXES = {".cif", ".mmcif"}
OUTPUT_ROOT = Path("pipeline_output")
PDB_ID = re.compile(r"[0-9][A-Za-z0-9]{3}")
RCSB_MMCIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"
# Output key -> (file name suffix, worker job key, name in the report).
OUTPUTS = {
    "structure": ("_cleaned.cif", "structure_output", "cleaned_structure"),
    "session": ("_curated.cxs", "session_output", "chimerax_session"),
    "atoms": ("_atoms.csv", "atom_output", "atoms"),
    "covalent": ("_covalent_bonds.csv", "covalent_output", "covalent_bonds"),
    "hydrogen": ("_hydrogen_bonds.csv", "hydrogen_output", "hydrogen_bonds"),
    "report": ("_curation.txt", "report_output", "curation_report"),
}


# ---------------------------------------------------------------------------
# Input: a local mmCIF file or a PDB ID downloaded from RCSB
# ---------------------------------------------------------------------------

def input_stem(path: Path) -> str:
    name = path.name[:-3] if path.name.lower().endswith(".gz") else path.name
    return Path(name).stem


def validate_input(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Input file does not exist: {path}")
    name = resolved.name[:-3] if resolved.suffix.lower() == ".gz" else resolved.name
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"Unsupported input type for {path}; expected: {allowed}")
    return resolved


def download_pdb_entry(pdb_id: str, directory: Path) -> Path:
    """Download one entry's mmCIF from the RCSB PDB into ``directory``."""
    pdb_id = pdb_id.upper()
    url = RCSB_MMCIF_URL.format(pdb_id=pdb_id)
    destination = directory / f"{pdb_id}.cif"
    print(f"Downloading {pdb_id} from {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            destination.write_bytes(response.read())
        return destination
    except urllib.error.HTTPError as error:
        status = error.code
    except urllib.error.URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise RuntimeError(
                f"Could not download {pdb_id} from RCSB ({error.reason}). Check your "
                "internet connection, or download the .cif yourself and pass its path."
            ) from error
        # python.org's macOS Python has no CA certificates until its "Install
        # Certificates.command" is run. The system curl uses the macOS keychain.
        status = curl_download(url, destination, pdb_id)
    if status == 200:
        return destination
    if status == 404:
        raise ValueError(f"PDB entry {pdb_id} was not found at RCSB.")
    raise RuntimeError(f"RCSB download of {pdb_id} failed: HTTP {status}.")


def curl_download(url: str, destination: Path, pdb_id: str) -> int:
    """Fetch ``url`` with the system curl; return the HTTP status code."""
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError(
            f"Could not download {pdb_id}: Python has no SSL certificates. On macOS, run "
            "'Install Certificates.command' in your Python folder under Applications."
        )
    completed = subprocess.run(
        [curl, "--silent", "--show-error", "--location", "--max-time", "120",
         "--output", str(destination), "--write-out", "%{http_code}", url],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Could not download {pdb_id} from RCSB with curl: {completed.stderr.strip()}"
        )
    return int(completed.stdout.strip() or 0)


def resolve_input(value: str, download_dir: Path) -> tuple[Path, str]:
    """Return ``(local mmCIF path, description for the report)``.

    An existing file is used as-is; otherwise a 4-character PDB ID is
    downloaded from RCSB into ``download_dir`` (deleted after the run).
    """
    path = Path(value).expanduser()
    if path.exists() or not PDB_ID.fullmatch(value):
        resolved = validate_input(path)
        return resolved, str(resolved)
    downloaded = download_pdb_entry(value, download_dir)
    return downloaded, f"RCSB PDB {value.upper()} ({RCSB_MMCIF_URL.format(pdb_id=value.upper())})"


# ---------------------------------------------------------------------------
# ChimeraX
# ---------------------------------------------------------------------------

def find_chimerax() -> Path:
    candidates = [Path(os.environ["CHIMERAX"]).expanduser()] if os.environ.get("CHIMERAX") else []
    for applications in (Path("/Applications"), Path.home() / "Applications"):
        # Reverse order puts ChimeraX.app before ChimeraX-1.x.app, then newest version.
        candidates += sorted(applications.glob("ChimeraX*.app/Contents/MacOS/ChimeraX"),
                             reverse=True)
    candidates += [Path(p) for p in map(shutil.which, ("ChimeraX", "chimerax")) if p]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise RuntimeError(
        "Could not find ChimeraX. Install it in /Applications or set the "
        "CHIMERAX environment variable to its executable."
    )


def run_chimerax(chimerax: Path, worker: Path, job: dict, directory: Path,
                 *, show_output: bool = False) -> None:
    """Run the worker script in ChimeraX without a GUI on one job."""
    job_path = directory / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    script = shlex.join([str(worker), "--job", str(job_path)])
    completed = subprocess.run(
        [str(chimerax), "--nogui", "--exit", "--script", script],
        check=False,
        stdout=None if show_output else subprocess.PIPE,
        stderr=None if show_output else subprocess.STDOUT,
        text=not show_output,
    )
    if completed.returncode != 0:
        if not show_output and completed.stdout:
            print(completed.stdout, file=sys.stderr, end="")
        raise RuntimeError(f"ChimeraX failed with exit code {completed.returncode}.")


def inspect_structure(input_path: Path, chimerax: Path, worker: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="curation_inspect_") as directory:
        output_path = Path(directory) / "inspection.json"
        run_chimerax(chimerax, worker, {"action": "inspect", "input_path": str(input_path),
                                        "inspection_output": str(output_path)}, Path(directory))
        if not output_path.is_file():
            raise RuntimeError("ChimeraX did not create the inspection manifest.")
        return json.loads(output_path.read_text(encoding="utf-8"))


def curate_structure(*, input_path: Path, chimerax: Path, worker: Path,
                     inspection: dict[str, Any], model_number: int, chains: list[str],
                     components: list[str], delete_solvent: bool, hbond_cutoff: float,
                     destinations: dict[str, Path]) -> None:
    """Run the curation job in a temporary folder, then move outputs into place."""
    with tempfile.TemporaryDirectory(prefix="curation_run_") as directory:
        temporary = {key: Path(directory) / path.name for key, path in destinations.items()}
        job = {
            "action": "curate",
            "input_path": str(input_path),
            "input_source": inspection.get("input_source", str(input_path)),
            "model_number": model_number,
            "selected_chains": chains,
            "kept_components": components,
            "delete_solvent": delete_solvent,
            **{job_key: str(temporary[key]) for key, (_, job_key, _) in OUTPUTS.items()},
            "relaxed_hbonds": True,
            "include_intraresidue": True,
            "hbond_energy_cutoff": hbond_cutoff,
            "inspection": inspection,
            "protonation": "ChimeraX addh defaults",
            "final_outputs": {name: str(destinations[key])
                              for key, (_, _, name) in OUTPUTS.items()},
        }
        run_chimerax(chimerax, worker, job, Path(directory), show_output=True)
        missing = [str(path) for path in temporary.values() if not path.is_file()]
        if missing:
            raise RuntimeError(
                "ChimeraX exited without creating expected output(s): " + ", ".join(missing))
        next(iter(destinations.values())).parent.mkdir(parents=True, exist_ok=True)
        for key, path in destinations.items():
            os.replace(temporary[key], path)


def open_chimerax_gui(chimerax: Path, session_path: Path) -> None:
    """Open a completed ChimeraX session in a detached GUI process."""
    subprocess.Popen([str(chimerax), str(session_path)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


# ---------------------------------------------------------------------------
# Terminal display and prompts
# ---------------------------------------------------------------------------

def render_table(headers: list[str], rows: list[list[object]]) -> str:
    rows = [[str(value) for value in row] for row in rows]
    widths = [max(len(text) for text in column) for column in zip(headers, *rows)]

    def line(values):
        return "  ".join(value.ljust(width) for value, width in zip(values, widths))

    return "\n".join([line(headers), line(["-" * width for width in widths]),
                      *map(line, rows)])


def print_inspection(inspection: dict[str, Any], model: dict[str, Any], model_number: int) -> None:
    print(f"\nInput: {inspection.get('input_source', inspection['input_path'])}")
    print(f"Model {model_number} of {len(inspection['models'])} "
          f"(ChimeraX model #{model['model_id']})")
    print("\nChains")
    print(render_table(
        ["CHAIN", "CLASS", "POLYMER", "OTHER", "WATER", "ATOMS", "DESCRIPTION"],
        [[c["chain_id"], c["class"], c["polymer_residues"], c["nonpolymer_residues"],
          c["water_residues"], c["atoms"], c.get("description", "")] for c in model["chains"]],
    ))
    if model["components"]:
        print("\nNon-polymer components")
        print(render_table(["ID", "CLASS", "ATOMS"],
                           [[c["id"], c["class"], c["atoms"]] for c in model["components"]]))
    print(f"\nWaters: {model['waters']['residues']} residues, {model['waters']['atoms']} atoms")
    if model.get("warnings"):
        print("\nWarnings")
        for warning in model["warnings"]:
            print(f"- {warning}")


def prompt_value(prompt: str, default: str = "", option: str = "") -> str:
    """Ask at the terminal; without one, say which option to pass instead."""
    if not sys.stdin.isatty():
        raise ValueError(f"No terminal to ask \"{prompt}\"; pass {option} on the command line.")
    suffix = f" [{default}]" if default else ""
    return input(f"{prompt}{suffix}: ").strip() or default


def confirm(prompt: str, option: str) -> bool:
    return prompt_value(prompt, "yes/no", option).lower() in {"y", "yes"}


def csv_values(value: str | None) -> list[str]:
    """Split a comma-separated selection, preserving item order."""
    return list(dict.fromkeys(item.strip() for item in (value or "").split(",") if item.strip()))


def choose_model(inspection: dict[str, Any], requested: int | None) -> int:
    count = len(inspection["models"])
    if requested is None and count == 1:
        return 1
    value = str(requested) if requested is not None else prompt_value(
        "Select model", "1", "--model N")
    if not value.isdigit():
        raise ValueError("Model selection must be a number.")
    if not 1 <= int(value) <= count:
        raise ValueError(f"Model {value} is unavailable; choose 1 through {count}.")
    return int(value)


def choose_contents(model: dict[str, Any], args) -> tuple[list[str], list[str], bool]:
    """Polymer chains, components to keep, and solvent deletion: from the
    command-line options, or prompted for when an option is missing."""
    polymer_chains = [c["chain_id"] for c in model["chains"] if c["polymer_residues"] > 0]
    value = args.chains if args.chains is not None else prompt_value(
        "Select polymer chains", ",".join(polymer_chains), "--chains")
    chains = polymer_chains if value.strip().lower() == "all" else csv_values(value)
    if not chains:
        raise ValueError("At least one polymer chain must be selected.")
    available = {c["chain_id"] for c in model["chains"]}
    unknown = [c for c in chains if c not in available]
    if unknown:
        raise ValueError(f"Unknown chain ID(s): {', '.join(unknown)}. "
                         f"Available chains: {', '.join(sorted(available))}")
    without_polymer = [c for c in chains if c not in polymer_chains]
    if without_polymer:
        raise ValueError("Chain selection must contain polymer chains; these have no "
                         f"polymer residues: {', '.join(without_polymer)}")

    components = []
    if model["components"] or args.components is not None:
        value = args.components if args.components is not None else prompt_value(
            "Components to retain (comma-separated IDs, or none)", "none", "--components")
        components = [] if value.strip().lower() == "none" else csv_values(value)
        unknown = [c for c in components if c not in {item["id"] for item in model["components"]}]
        if unknown:
            raise ValueError("Unknown component ID(s): " + ", ".join(unknown))

    delete_solvent = False
    water_count = int(model.get("waters", {}).get("residues", 0))
    if water_count:
        if args.delete_solvent is not None:
            delete_solvent = args.delete_solvent
        else:
            answer = prompt_value("Delete all solvent molecules?", "yes/no",
                                  "--delete-solvent or --keep-solvent").lower()
            if answer not in {"y", "yes", "n", "no"}:
                raise ValueError("Solvent choice must be yes or no.")
            delete_solvent = answer in {"y", "yes"}
        if delete_solvent:
            print("WARNING: ChimeraX will delete every residue classified as solvent "
                  f"({water_count} deposited water residue(s) in this model). ")
    return chains, components, delete_solvent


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
    gui = parser.add_mutually_exclusive_group()
    gui.add_argument("--open", dest="open_session", action="store_true", default=None,
                     help="Open the curated session in the ChimeraX GUI when done.")
    gui.add_argument("--no-open", dest="open_session", action="store_false",
                     help="Do not open the session when done.")
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def equivalent_command(input_value: str, model_number: int, chains: list[str],
                       components: list[str], delete_solvent: bool, cutoff: float) -> str:
    """The one-line command that repeats these choices without prompts."""
    return shlex.join([
        "python3", "run_pipeline.py", input_value, "--model", str(model_number),
        "--chains", ",".join(chains), "--components", ",".join(components) or "none",
        "--delete-solvent" if delete_solvent else "--keep-solvent",
        "--hbond-cutoff", str(cutoff), "--yes",
    ])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # A downloaded PDB entry lives here only for this run.
    download_dir = Path(tempfile.mkdtemp(prefix="pdb_download_"))
    try:
        chimerax = find_chimerax()
        input_path, input_source = resolve_input(args.input, download_dir)
        worker = Path(__file__).with_name("chimerax_pipeline_worker.py").resolve()
        if not worker.is_file():
            raise RuntimeError(f"Missing ChimeraX worker script: {worker}")
        inspection = inspect_structure(input_path, chimerax, worker)
        inspection["input_source"] = input_source

        model_number = choose_model(inspection, args.model)
        model = inspection["models"][model_number - 1]
        print_inspection(inspection, model, model_number)
        chains, components, delete_solvent = choose_contents(model, args)
        print("\nCuration selection")
        print(f"- Model: {model_number}")
        print(f"- Polymer chains: {', '.join(chains)}")
        print(f"- Non-polymer components: {', '.join(components) or 'none'}")
        print(f"- Solvent: {'delete all' if delete_solvent else 'keep all'}")
        print(f"- H-bonds kept: Mayo energy < {args.hbond_cutoff} kcal/mol")
        print("\nSame run without prompts:\n  " + equivalent_command(
            args.input, model_number, chains, components, delete_solvent, args.hbond_cutoff))

        stem = input_stem(input_path)
        destinations = {key: OUTPUT_ROOT.resolve() / stem / f"{stem}{suffix}"
                        for key, (suffix, _, _) in OUTPUTS.items()}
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

        curate_structure(input_path=input_path, chimerax=chimerax, worker=worker,
                         inspection=inspection, model_number=model_number, chains=chains,
                         components=components, delete_solvent=delete_solvent,
                         hbond_cutoff=args.hbond_cutoff, destinations=destinations)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)

    print("\nCreated curated dataset:")
    for path in destinations.values():
        print(f"- {path}")
    open_session = args.open_session
    if open_session is None:
        open_session = sys.stdin.isatty() and confirm("Open session in ChimeraX?", "--open")
    if open_session:
        try:
            open_chimerax_gui(chimerax, destinations["session"])
        except OSError as error:
            print(f"warning: could not open ChimeraX GUI: {error}", file=sys.stderr)
        else:
            print(f"Opened ChimeraX GUI with {destinations['session']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
