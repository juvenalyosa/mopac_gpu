"""Optional QM/MM-GBSA / PBSA binding-energy calculation for EDensityDock poses.

This module is intentionally *optional* and lazily imports its scientific
dependencies (OpenMM, RDKit, OpenFF, openmmforcefields, PDBFixer).  When they
are absent, :func:`check_qmmm_environment` reports exactly what is missing and
the normal PM7/COSMO binding-energy workflow is unaffected.

Protocol (single-trajectory endpoint, no entropy):
  1. Read the selected pose from ``results/top_poses/top_N.pdb`` and the
     receptor from ``reference/protein_clean.pdb`` (repaired with PDBFixer if
     available).
  2. Parameterize the protein with Amber14/ff14SB and the ligand with GAFF2 /
     AM1-BCC (fallback: OpenFF SMIRNOFF 2.1.0 with MMFF94 charges).
  3. Optionally minimize the complex in MM implicit solvent (OBC2/GBSA) with
     weak heavy-atom positional restraints.
  4. Evaluate the gas-phase QM/MM interaction:
        E_int = E_QM/MM(complejo) - E_QM(ligando, gas) - E_MM(receptor)
     with PM7 (MOPAC GPU library, electrostatic embedding in all receptor MM
     point charges) for the QM ligand.
  5. Evaluate continuum solvation for complex, receptor and ligand:
        GBSA: OpenMM OBC2 (igb=5, ACE nonpolar)
        PBSA: linearized finite-difference Poisson-Boltzmann (self-contained
              NumPy solver) + LCPO surface-area nonpolar term
  6. Report
        ΔG_QM/MM-GBSA = E_int + ΔG_solv(GBSA)
        ΔG_QM/MM-PBSA = E_int + ΔG_solv(PBSA)
     (all in kcal/mol, without configurational/translational entropy).

The default is ``mode="gbsa"``.  ``mode="pbsa"`` and ``mode="both"`` are
available; the built-in PB solver is CPU/NumPy and can take minutes on large
receptors, so ``pb_spacing_A`` (default 1.0 Å) is exposed.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Colab/Jupyter exports a matplotlib backend path that may not exist inside
# an isolated conda environment; force the non-interactive Agg backend.
if "matplotlib_inline" in os.environ.get("MPLBACKEND", ""):
    os.environ["MPLBACKEND"] = "Agg"

CACHE_VERSION = 1
KCAL_TO_KJ = 4.184
KJ_TO_KCAL = 1.0 / KCAL_TO_KJ
COULOMB_KCAL_A = 332.063713299  # kcal mol^-1 A e^-2
DEFAULT_SOLVENT_DIELECTRIC = 78.5
DEFAULT_SOLUTE_DIELECTRIC = 1.0
DEFAULT_TEMPERATURE_K = 298.15
DEFAULT_IONIC_STRENGTH_M = 0.0
DEFAULT_PH = 7.0
DEFAULT_QM_MODEL = 0  # PM7 in mopac_gpu (mopac_api.F90: PM7=0)
DEFAULT_QM_TOLERANCE = 0.01
DEFAULT_MIN_RESTRAINT_K = 5000.0  # kJ mol^-1 nm^-2 on heavy atoms
DEFAULT_PB_SPACING_A = 1.0
DEFAULT_PB_MARGIN_A = 12.0
DEFAULT_PB_MAX_ITER = 1200
DEFAULT_PB_TOL = 1.0e-4
DEFAULT_PB_PROBE_A = 0.0
MAX_PB_GRID_POINTS = 4_000_000
_MOPAC_CPU_FALLBACK = False


def _is_mopac_init_error(exc: Exception) -> bool:
    msg = str(exc)
    return ("mozyme_qmmm_init failed" in msg or "no QM/MM session is open" in msg
            or "already allocated variable" in msg or "mozyme_qmmm_step" in msg)


def _read_charge_from_mop(path: Path) -> int:
    try:
        first = path.read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return 0
    m = re.search(r"CHARGE\s*=\s*(-?\d+)", first, re.I)
    return int(m.group(1)) if m else 0


def _pose_conformer(run_dir: Path, pose_rank: int) -> int:
    csv_path = run_dir / "results" / "top_poses" / "top_poses.csv"
    try:
        with csv_path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    if int(str(row.get("rank", "")).strip()) == int(pose_rank):
                        return int(float(str(row.get("conformer", "0")).strip() or 0))
                except (TypeError, ValueError):
                    continue
    except OSError:
        pass
    return 0


def _ligand_charge(run_dir: Path, conformer: int) -> int:
    candidates = [
        run_dir / "ligand" / f"qm_lig_{conformer:02d}" / "lig.mop",
        run_dir / "ligand" / "lig.mop",
    ]
    for c in candidates:
        if c.is_file():
            return _read_charge_from_mop(c)
    return 0


# ---------------------------------------------------------------------------
# Environment discovery / availability
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _candidate_qmmm_dirs() -> list[Path]:
    here = Path(__file__).resolve()
    root = _repo_root()
    home = Path.home()
    out: list[Path] = []
    for env in ("EDOCK_QMMM_DIR", "MOPAC_QMMM_DIR"):
        val = os.environ.get(env, "").strip()
        if val:
            out.append(Path(val).expanduser())
    out += [
        root / "mopac_gpu" / "scripts" / "qmmm",
        home / "electronic_docking" / "mopac_gpu" / "scripts" / "qmmm",
        home / "mopac_gpu" / "scripts" / "qmmm",
        Path("/content/mopac_gpu/scripts/qmmm"),
        Path("/content/build/scripts/qmmm"),
    ]
    for parent in here.parents:
        out.append(parent / "mopac_gpu" / "scripts" / "qmmm")
    return out


def resolve_qmmm_backend_dir() -> str:
    """Directory containing openmm_mopac.py / mopac_qmmm_api.py, or ''."""
    required = ("openmm_mopac.py", "mopac_qmmm_api.py",
                "qmmm_mm_gpu.py", "qmmm_pme.py")
    seen: set[str] = set()
    for d in _candidate_qmmm_dirs():
        key = str(d)
        if key in seen:
            continue
        seen.add(key)
        try:
            if d.is_dir() and all((d / f).is_file() for f in required):
                return str(d.resolve())
        except OSError:
            continue
    return ""


def resolve_libmopac(lib_path: str = "", mopac_bin: str = "") -> str:
    """Locate the MOPAC shared library used by the MOPAC QM/MM API."""
    candidates: list[Path] = []
    for raw in (lib_path, os.environ.get("MOPAC_LIBMOPAC", ""),
                os.environ.get("MOPAC_LIB", "")):
        if raw and str(raw).strip():
            candidates.append(Path(str(raw)).expanduser())
    root = _repo_root()
    home = Path.home()
    mp = Path(mopac_bin).expanduser() if mopac_bin else None
    if mp is not None and mp.is_file():
        base = mp.parent
        candidates += [
            base / "libmopac.so", base / "libmopac.dylib",
            base / "libmopac.2.dylib", base.parent / "libmopac.so",
            base.parent / "libmopac.dylib",
        ]
    names = ("libmopac.so", "libmopac.dylib", "libmopac.2.dylib")
    for base in (root / "mopac_gpu", home / "electronic_docking" / "mopac_gpu",
                 home / "mopac_gpu", Path("/content/mopac_gpu")):
        for sub in ("build", "build-cpu", "build_cpu", "build-release",
                    "build-release-gpu", "build-gpu", ""):
            b = base / sub if sub else base
            for nm in names:
                candidates.append(b / nm)
    for c in candidates:
        try:
            if c.is_file():
                return str(c.resolve())
        except OSError:
            continue
    return ""


def _module_available(name: str) -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def check_qmmm_environment(lib_path: str = "", platform: str = "",
                           require_gpu: bool = False) -> dict[str, Any]:
    """Report whether the optional QM/MM-GBSA/PBSA stack is usable."""
    missing: list[str] = []
    modules = {
        "numpy": "numpy",
        "scipy": "scipy",
        "openmm": "openmm",
        "openmm.app": "openmm",
        "rdkit": "rdkit",
        "openff.toolkit": "openff-toolkit",
        "openmmforcefields": "openmmforcefields",
        "pdbfixer": "pdbfixer",
    }
    module_status = {m: _module_available(m) for m in modules}
    for m, pkg in modules.items():
        if not module_status[m] and pkg not in missing:
            missing.append(pkg)
    backend = resolve_qmmm_backend_dir()
    if not backend:
        missing.append("mopac_gpu/scripts/qmmm (openmm_mopac.py)")
    lib = resolve_libmopac(lib_path)
    if not lib:
        missing.append("libmopac (.so/.dylib built from mopac_gpu)")
    platforms: list[str] = []
    openmm_version = ""
    gpu_available = False
    selected = ""
    if module_status["openmm"]:
        try:
            import openmm as mm
            openmm_version = getattr(mm, "__version__", "")
            platforms = [mm.Platform.getPlatform(i).getName()
                         for i in range(mm.Platform.getNumPlatforms())]
            gpu_available = "CUDA" in platforms
            requested = (platform or "auto").strip()
            if requested.lower() == "auto":
                selected = "CUDA" if "CUDA" in platforms else (
                    "CPU" if "CPU" in platforms else
                    ("Reference" if "Reference" in platforms else
                     (platforms[0] if platforms else "")))
            else:
                selected = requested
            if selected and selected not in platforms:
                missing.append(f"plataforma OpenMM '{selected}'")
            if require_gpu and not gpu_available:
                missing.append("GPU CUDA de OpenMM")
        except Exception as exc:
            missing.append(f"OpenMM: {exc}")
    if not module_status["pdbfixer"]:
        # PDBFixer is strongly recommended but not strictly required if the
        # receptor PDB is already complete; keep it listed as missing.
        pass
    # AmberTools (antechamber) is optional: without it we fall back to
    # OpenFF SMIRNOFF/MMFF94.  Report the fallback state, not as missing.
    _configure_toolkit_path()
    antechamber = shutil.which("antechamber")
    return {
        "ok": not missing,
        "missing": missing,
        "modules": module_status,
        "backend_dir": backend,
        "libmopac": lib,
        "libmopac_kind": ("cpu-build" if "build-cpu" in lib or "build_cpu" in lib
                          else ("gpu-or-release-build" if lib else "")),
        "platforms": platforms,
        "platform_selected": selected,
        "platform_requested": platform or "auto",
        "gpu_available": gpu_available,
        "cuda_available": gpu_available,
        "openmm_version": openmm_version,
        "antechamber": antechamber or "",
        "ligand_forcefield_default": ("gaff-2.11/am1bcc" if antechamber
                                      else "openff-2.1.0/mmff94"),
        "note": ("QM/MM-GBSA/PBSA usa OpenMM + MOPAC GPU (libmopac) con "
                 "PM7 y solvatación implícita; sin entropía configuracional."),
    }


# ---------------------------------------------------------------------------
# Geometry / topology helpers
# ---------------------------------------------------------------------------

def _positions_to_quantity(xyz_A, mm, unit):
    import numpy as np
    return np.asarray(xyz_A, dtype=float) * unit.angstrom


def _prepare_rdkit_ligand(pose_pdb: Path, formal_charge: int) -> tuple[Any, dict[str, Any]]:
    """Read the ligand pose and perceive bond orders/formal charges with RDKit."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    # A sidecar SDF with the same stem (e.g. top_1.sdf next to top_1.pdb)
    # carries validated bond orders/formal charges and takes precedence.
    sidecar = pose_pdb.with_suffix(".sdf")
    if sidecar.is_file():
        try:
            mol_sdf = Chem.MolFromMolFile(str(sidecar), removeHs=False, sanitize=True)
        except Exception:
            mol_sdf = None
        if mol_sdf is not None and mol_sdf.GetNumAtoms() > 0:
            if not any(a.GetAtomicNum() == 1 for a in mol_sdf.GetAtoms()):
                mol_sdf = Chem.AddHs(mol_sdf, addCoords=True)
            actual_charge = int(Chem.GetFormalCharge(mol_sdf))
            info = {
                "input_atoms": mol_sdf.GetNumAtoms(),
                "input_hydrogens": sum(1 for a in mol_sdf.GetAtoms()
                                       if a.GetAtomicNum() == 1),
                "added_hydrogens": False,
                "formal_charge": actual_charge,
                "requested_charge": int(formal_charge),
                "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol_sdf)),
                "heavy_atoms": sum(1 for a in mol_sdf.GetAtoms()
                                   if a.GetAtomicNum() > 1),
                "source": "sidecar_sdf",
            }
            return mol_sdf, info

    mol = Chem.MolFromPDBFile(str(pose_pdb), removeHs=False,
                              sanitize=False, proximityBonding=False)
    if mol is None:
        raise ValueError(f"RDKit no pudo leer la pose: {pose_pdb}")
    n_in = mol.GetNumAtoms()
    n_h_in = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 1)
    added_h = False
    # Clear any perceived single bonds; DetermineBonds assigns bond orders
    # from the 3D coordinates and the requested total charge.
    rw = Chem.RWMol(mol)
    for b in list(rw.GetBonds()):
        rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    mol = rw.GetMol()
    charge = int(formal_charge)
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=charge)
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError(
            f"No se pudieron asignar órdenes de enlace al ligando {pose_pdb.name} "
            f"(carga supuesta {charge}): {exc}. La pose debe incluir hidrógenos "
            "explícitos; revisa la protonación/carga con --ligand-charge.") from exc
    if n_h_in == 0:
        # Docking poses normally carry hydrogens; if a pose has only heavy
        # atoms, add them with coordinates so the QM region is complete.
        mol = Chem.AddHs(mol, addCoords=True)
        added_h = True
    actual_charge = int(Chem.GetFormalCharge(mol))
    info = {
        "input_atoms": n_in,
        "input_hydrogens": n_h_in,
        "added_hydrogens": added_h,
        "formal_charge": actual_charge,
        "requested_charge": charge,
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "heavy_atoms": sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1),
        "source": "pdb_bond_perception",
    }
    return mol, info


def _ligand_topology_from_mol(mol, app):
    """Build an OpenMM Topology/positions for the RDKit ligand pose."""
    import openmm as mm
    import openmm.unit as unit

    top = app.Topology()
    chain = top.addChain("L")
    residue = top.addResidue("LIG", chain, "1")
    conf = mol.GetConformer()
    atoms = []
    xyz: list[tuple[float, float, float]] = []
    for a in mol.GetAtoms():
        info = a.GetPDBResidueInfo()
        raw = info.GetName().strip() if info is not None else ""
        name = raw or (a.GetSymbol() + str(a.GetIdx() + 1))
        elem = app.Element.getByAtomicNumber(int(a.GetAtomicNum()))
        atoms.append(top.addAtom(name, elem, residue))
        p = conf.GetAtomPosition(a.GetIdx())
        xyz.append((float(p.x), float(p.y), float(p.z)))
    for b in mol.GetBonds():
        top.addBond(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()])
    positions = _positions_to_quantity(xyz, mm, unit)
    return top, positions, xyz


def _prepare_protein(receptor_pdb: Path, ph: float = DEFAULT_PH):
    """Repair missing heavy atoms (PDBFixer) and add hydrogens (Amber14)."""
    import openmm.app as app

    warnings: list[str] = []
    missing_residues = 0
    missing_atoms = 0
    try:
        from pdbfixer import PDBFixer
        fixer = PDBFixer(filename=str(receptor_pdb))
        fixer.findMissingResidues()
        # Unresolved loops are not modelled: keep the crystal coordinates.
        if fixer.missingResidues:
            missing_residues = int(sum(len(v) for v in fixer.missingResidues.values()))
            warnings.append(
                f"PDBFixer detectó {missing_residues} residuo(s) faltante(s); "
                "no se añadieron bucles ausentes.")
            fixer.missingResidues = {}
        fixer.findMissingAtoms()
        missing_atoms = int(sum(len(v) for v in fixer.missingAtoms.values()))
        if fixer.missingAtoms or fixer.missingTerminals:
            fixer.addMissingAtoms()
        top0, pos0 = fixer.topology, fixer.positions
    except ImportError:
        pdb = app.PDBFile(str(receptor_pdb))
        top0, pos0 = pdb.topology, pdb.positions
        warnings.append("PDBFixer no instalado; no se repararon átomos faltantes.")
    except Exception as exc:
        raise RuntimeError(f"No se pudo preparar la proteína {receptor_pdb}: {exc}") from exc

    ff_amber = app.ForceField("amber14-all.xml")
    mod = app.Modeller(top0, pos0)
    standard_aa = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
        "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
        "TYR", "VAL",
    }
    isolated_residues = []
    try:
        chains = list(mod.topology.chains())
        if len(chains) > 1:
            for chain in chains:
                residues = list(chain.residues())
                if len(residues) == 1 and residues[0].name in standard_aa:
                    isolated_residues.append(residues[0])
        if isolated_residues:
            names = [f"{r.name} {r.chain.id}:{r.id}" for r in isolated_residues]
            mod.delete([a for r in isolated_residues for a in r.atoms()])
            warnings.append(
                "residuo(s) aislado(s) de una sola cadena eliminado(s) del receptor: "
                + ", ".join(names))
    except Exception:
        isolated_residues = []
    try:
        mod.addHydrogens(ff_amber, pH=float(ph))
    except Exception as exc:
        raise RuntimeError(
            f"No se pudieron añadir hidrógenos a la proteína {receptor_pdb}: {exc}") from exc
    info = {
        "receptor_pdb": str(receptor_pdb),
        "missing_residues_skipped": missing_residues,
        "missing_atoms_added": missing_atoms,
        "protein_atoms": mod.topology.getNumAtoms(),
        "protein_residues": mod.topology.getNumResidues(),
        "isolated_residues_removed": [
            f"{r.name} {r.chain.id}:{r.id}" for r in isolated_residues],
        "ph": float(ph),
    }
    return mod, info, warnings


def _configure_toolkit_path() -> None:
    """Make AmberTools binaries shipped in the active environment visible."""
    envbin = str(Path(sys.executable).resolve().parent)
    path = os.environ.get("PATH", "")
    parts = path.split(os.pathsep) if path else []
    if envbin not in parts:
        os.environ["PATH"] = envbin + os.pathsep + path
    if not os.environ.get("AMBERHOME"):
        os.environ["AMBERHOME"] = str(Path(sys.executable).resolve().parents[1])


def _am1bcc_charges_antechamber(ligand_mol, charge: int) -> list[float]:
    """Run antechamber AM1-BCC directly and return charges in ligand atom order.

    AmberTools 19 in some conda builds rejects the ``-dr no`` / ``-pf yes``
    flags that OpenFF's wrapper adds, but the plain antechamber invocation
    works; this helper keeps GAFF2/AM1-BCC usable without that wrapper.
    """
    import subprocess
    import tempfile
    _configure_toolkit_path()
    from rdkit import Chem

    n = ligand_mol.GetNumAtoms()
    last_err = ""
    # In a few AmberTools builds ``sqm`` intermittently returns a zero-electron
    # input; simple retries make AM1-BCC reliable.
    for attempt in range(4):
        with tempfile.TemporaryDirectory(prefix="edock_am1bcc_") as td:
            td_path = Path(td)
            sdf = td_path / "ligand.sdf"
            mol2 = td_path / "ligand.mol2"
            Chem.MolToMolFile(ligand_mol, str(sdf), kekulize=True)
            env = dict(os.environ)
            env["PATH"] = os.environ.get("PATH", "")
            env["AMBERHOME"] = os.environ.get("AMBERHOME", "")
            cmd = [
                "antechamber", "-i", "ligand.sdf", "-fi", "sdf",
                "-o", "ligand.mol2", "-fo", "mol2", "-c", "bcc",
                "-nc", str(int(charge)), "-at", "gaff2", "-s", "0",
            ]
            try:
                proc = subprocess.run(cmd, cwd=str(td_path), env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, timeout=300)
            except Exception as exc:
                last_err = str(exc)
                continue
            if proc.returncode != 0 or not mol2.is_file():
                last_err = (proc.stdout or "")[-800:]
                continue
            lines = mol2.read_text(errors="replace").splitlines()
            in_atoms = False
            charges: list[float] = []
            for line in lines:
                if line.startswith("@<TRIPOS>ATOM"):
                    in_atoms = True
                    continue
                if line.startswith("@<TRIPOS>") and in_atoms:
                    break
                if in_atoms and line.strip():
                    parts = line.split()
                    if len(parts) >= 9:
                        charges.append(float(parts[8]))
            if len(charges) < n:
                last_err = f"antechamber devolvió {len(charges)} cargas para {n} átomos"
                continue
            charges = charges[:n]
            delta = float(int(round(sum(charges)))) - sum(charges)
            if abs(delta) > 1e-6 and n:
                charges[0] += delta
            return charges
    raise RuntimeError("antechamber AM1-BCC falló tras 4 intentos: " + last_err)


def _gaff_generator_class():
    from openmmforcefields.generators import GAFFTemplateGenerator
    import shutil as _shutil
    import subprocess as _subprocess
    import tempfile as _tempfile

    class _EDockGAFFTemplateGenerator(GAFFTemplateGenerator):
        """GAFF generator that calls antechamber without the -dr flag."""

        def _run_antechamber(self, molecule_filename, input_format="sdf",
                             gaff_mol2_filename=None, frcmod_filename=None,
                             verbosity=0):
            if gaff_mol2_filename is None:
                gaff_mol2_filename = "molecule.gaff.mol2"
            if frcmod_filename is None:
                frcmod_filename = "molecule.frcmod"
            molecule_filename = os.path.abspath(molecule_filename)
            gaff_mol2_filename = os.path.abspath(gaff_mol2_filename)
            frcmod_filename = os.path.abspath(frcmod_filename)
            with _tempfile.TemporaryDirectory() as tmpdir:
                cwd = os.getcwd()
                try:
                    os.chdir(tmpdir)
                    local_input = "in." + input_format
                    _shutil.copy(molecule_filename, local_input)
                    if self._gaff_major_version == "1":
                        atom_type = "gaff"
                    elif self._gaff_major_version == "2":
                        atom_type = "gaff2"
                    else:
                        raise ValueError(
                            f"gaff major version {self._gaff_major_version} unknown")
                    # Expected atom count from the SDF/MDL input.
                    expected_atoms = 0
                    try:
                        with open(local_input, errors="replace") as fh:
                            for j, line in enumerate(fh):
                                if j == 3:
                                    expected_atoms = int(line[0:3].strip())
                                    break
                    except Exception:
                        expected_atoms = 0
                    cmd = (f"antechamber -i {local_input} -fi {input_format} "
                           f"-o out.mol2 -fo mol2 -s {int(verbosity)} -at {atom_type}")
                    output = ""
                    atom_count = 0
                    for _try in range(5):
                        try:
                            os.remove("out.mol2")
                        except OSError:
                            pass
                        output = _subprocess.getoutput(cmd)
                        if not os.path.exists("out.mol2"):
                            continue
                        mol2_text = Path("out.mol2").read_text(errors="replace")
                        in_atoms = False
                        atom_count = 0
                        for line in mol2_text.splitlines():
                            if line.startswith("@<TRIPOS>ATOM"):
                                in_atoms = True
                                continue
                            if line.startswith("@<TRIPOS>") and in_atoms:
                                break
                            if in_atoms and line.strip():
                                atom_count += 1
                        if atom_count > 0 and (expected_atoms == 0 or atom_count == expected_atoms):
                            break
                    if not os.path.exists("out.mol2"):
                        raise RuntimeError(
                            "antechamber no produjo out.mol2\n" + cmd + "\n" + output[-1500:])
                    if atom_count == 0 or (expected_atoms and atom_count != expected_atoms):
                        raise RuntimeError(
                            f"antechamber generó un mol2 inválido ({atom_count} átomos, "
                            f"esperados {expected_atoms})\n" + cmd + "\n" + output[-800:])
                    _shutil.copy(self.gaff_dat_filename, "gaff.dat")
                    cmd = (f"parmchk2 -i out.mol2 -f mol2 -p gaff.dat "
                           f"-o out.frcmod -s {self._gaff_major_version} -a Y")
                    output = _subprocess.getoutput(cmd)
                    if not os.path.exists("out.frcmod"):
                        raise RuntimeError(
                            "parmchk2 no produjo out.frcmod\n" + cmd + "\n" + output[-1500:])
                    _shutil.copy("out.mol2", gaff_mol2_filename)
                    _shutil.copy("out.frcmod", frcmod_filename)
                finally:
                    os.chdir(cwd)
            return gaff_mol2_filename, frcmod_filename

    return _EDockGAFFTemplateGenerator


def _build_ligand_forcefield(full_topology, ligand_mol, mm, app,
                             forcefield_choice: str = "auto"):
    """Return (ForceField, ligand_forcefield_name, warnings).

    Tries GAFF2/AM1-BCC (requires antechamber) first, validates the generated
    template by creating the full system, then falls back to OpenFF SMIRNOFF
    2.1.0 with MMFF94 charges (no AmberTools required).
    """
    # PATH/AMBERHOME must be set before OpenFF is imported so that its
    # ToolkitRegistry discovers AmberTools binaries from the active env.
    _configure_toolkit_path()
    from openff.toolkit import Molecule as OFFMolecule

    warnings: list[str] = []
    choice = (forcefield_choice or "auto").lower()
    attempts: list[str] = []
    if choice in ("auto", "gaff", "gaff-2.11", "gaff2"):
        if shutil.which("antechamber"):
            last_err = ""
            for attempt in range(3):
                try:
                    # Precompute AM1-BCC charges directly (bypasses the
                    # OpenFF AmberTools wrapper's incompatible flags).
                    from rdkit import Chem as _Chem
                    formal_q = int(_Chem.GetFormalCharge(ligand_mol))
                    charges = _am1bcc_charges_antechamber(ligand_mol, formal_q)
                    off = OFFMolecule.from_rdkit(ligand_mol, allow_undefined_stereo=True)
                    from openff.units import unit as _offunit
                    import numpy as _np
                    off.partial_charges = _np.asarray(charges, float) * _offunit.elementary_charge
                    GAFFGen = _gaff_generator_class()
                    gen = GAFFGen(molecules=[off], forcefield="gaff-2.11")
                    ff = app.ForceField("amber14-all.xml")
                    ff.registerTemplateGenerator(gen.generator)
                    _ = ff.createSystem(full_topology, nonbondedMethod=app.NoCutoff,
                                        constraints=None)
                    return ff, "gaff-2.11/am1bcc", warnings
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    attempts.append(f"gaff intento {attempt + 1}: {last_err}")
            warnings.append(
                "GAFF2/AM1-BCC falló (" + last_err[-240:] +
                "); se intenta OpenFF SMIRNOFF 2.1.0.")
        else:
            warnings.append("antechamber no está en PATH; se usa OpenFF SMIRNOFF 2.1.0.")
    if choice in ("auto", "smirnoff", "openff", "openff-2.1.0"):
        try:
            off = OFFMolecule.from_rdkit(ligand_mol, allow_undefined_stereo=True)
            # User-provided charges avoid the AM1-BCC/AmberTools dependency.
            charged = False
            for method in ("mmff94", "gasteiger"):
                try:
                    off.assign_partial_charges(partial_charge_method=method)
                    charged = True
                    break
                except Exception:
                    continue
            if not charged:
                raise RuntimeError("RDKit no pudo asignar cargas MMFF94/Gasteiger")
            from openmmforcefields.generators import SMIRNOFFTemplateGenerator
            gen = SMIRNOFFTemplateGenerator(molecules=[off], forcefield="openff-2.1.0")
            ff = app.ForceField("amber14-all.xml")
            ff.registerTemplateGenerator(gen.generator)
            import warnings as _warnings
            with _warnings.catch_warnings():
                _warnings.filterwarnings("ignore", message=".*Preset charges.*")
                _warnings.filterwarnings("ignore", category=UserWarning)
                _ = ff.createSystem(full_topology, nonbondedMethod=app.NoCutoff,
                                    constraints=None)
            return ff, "openff-2.1.0/mmff94", warnings
        except Exception as exc:
            attempts.append(f"SMIRNOFF: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "No se pudo parametrizar el ligando con GAFF2/AM1-BCC ni con "
        "OpenFF SMIRNOFF 2.1.0. " + "; ".join(attempts[-4:]))


def _choose_platform(openmm, platform: str = "auto", require_gpu: bool = False):
    names = [openmm.Platform.getPlatform(i).getName()
             for i in range(openmm.Platform.getNumPlatforms())]
    requested = (platform or "auto").strip()
    if requested.lower() == "auto":
        pick = "CUDA" if "CUDA" in names else (
            "CPU" if "CPU" in names else ("Reference" if "Reference" in names else names[0]))
    else:
        pick = requested
    if pick not in names:
        raise RuntimeError(f"Plataforma OpenMM no disponible: {pick} (disponibles: {names})")
    if require_gpu and pick != "CUDA":
        raise RuntimeError("Se requiere la plataforma CUDA de OpenMM (--gpu).")
    plat = openmm.Platform.getPlatformByName(pick)
    props: dict[str, str] = {}
    if pick == "CPU":
        props["Threads"] = str(max(1, min(os.cpu_count() or 1, 12)))
        props["DeterministicForces"] = "true"
    elif pick == "CUDA":
        props["Precision"] = "mixed"
    return pick, plat, props


# ---------------------------------------------------------------------------
# GBSA (OpenMM OBC2)
# ---------------------------------------------------------------------------

def _kappa_nm_inv(ionic_strength_M: float) -> float:
    if ionic_strength_M is None or ionic_strength_M <= 0:
        return 0.0
    # Debye length at 298 K: 0.304 nm / sqrt(I/M)
    return math.sqrt(float(ionic_strength_M)) / 0.304


def _gbsa_energy_kcal(charges, params, xyz_A, platform_obj, platform_props,
                      solvent_dielectric: float = DEFAULT_SOLVENT_DIELECTRIC,
                      solute_dielectric: float = DEFAULT_SOLUTE_DIELECTRIC,
                      ionic_strength_M: float = DEFAULT_IONIC_STRENGTH_M,
                      cutoff_nm: float | None = None,
                      sa: str | None = "ACE") -> float:
    """Evaluate OBC2 GBSA solvation energy (kcal/mol) for a subset."""
    import openmm as mm
    import openmm.unit as unit
    from openmm.app.internal.customgbforces import GBSAOBC2Force

    force = GBSAOBC2Force(
        solventDielectric=float(solvent_dielectric),
        soluteDielectric=float(solute_dielectric),
        SA=sa, cutoff=cutoff_nm, kappa=_kappa_nm_inv(ionic_strength_M))
    if cutoff_nm is not None:
        force.setNonbondedMethod(mm.CustomGBForce.CutoffNonPeriodic)
        force.setCutoffDistance(float(cutoff_nm) * unit.nanometer)
    else:
        force.setNonbondedMethod(mm.CustomGBForce.NoCutoff)
    for q, p in zip(charges, params):
        force.addParticle([float(q), float(p[0]), float(p[1])])
    force.finalize()
    system = mm.System()
    for _ in range(len(charges)):
        system.addParticle(1.0)
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform_obj, platform_props)
    context.setPositions(_positions_to_quantity(xyz_A, mm, unit))
    e = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return float(e) * KJ_TO_KCAL


# ---------------------------------------------------------------------------
# PBSA: finite-difference linearized Poisson-Boltzmann + LCPO nonpolar
# ---------------------------------------------------------------------------

def solve_linear_pb(
    positions_A,
    charges_e,
    radii_A,
    *,
    spacing_A: float = DEFAULT_PB_SPACING_A,
    margin_A: float = DEFAULT_PB_MARGIN_A,
    solvent_dielectric: float = DEFAULT_SOLVENT_DIELECTRIC,
    solute_dielectric: float = DEFAULT_SOLUTE_DIELECTRIC,
    ionic_strength_M: float = DEFAULT_IONIC_STRENGTH_M,
    temperature_K: float = DEFAULT_TEMPERATURE_K,
    probe_radius_A: float = DEFAULT_PB_PROBE_A,
    max_iter: int = DEFAULT_PB_MAX_ITER,
    tol: float = DEFAULT_PB_TOL,
    omega: float = 1.8,
    max_grid_points: int = MAX_PB_GRID_POINTS,
) -> dict[str, Any]:
    """Solve the linearized PB equation and return polar solvation energy.

    The solute cavity is the union of atomic spheres (radius_i + probe_radius).
    The dielectric is solute_dielectric inside and solvent_dielectric outside;
    the ionic strength enters only outside the solute (Debye-Huckel).  The
    energy is the reaction-field energy
        G_pol = 1/2 sum_i q_i [phi_solv(r_i) - phi_vac(r_i)]
    in kcal/mol.  The vacuum reference is solved on the same grid with uniform
    solute dielectric, which cancels the grid self-potential.
    """
    import numpy as np

    pos = np.asarray(positions_A, dtype=float).reshape(-1, 3)
    q = np.asarray(charges_e, dtype=float).reshape(-1)
    rad = np.asarray(radii_A, dtype=float).reshape(-1) + float(probe_radius_A)
    if not (len(pos) == len(q) == len(rad)):
        raise ValueError("positions, charges y radios deben tener la misma longitud")
    if len(pos) == 0:
        return {"polar_kcal_mol": 0.0, "grid": [0, 0, 0], "converged": True,
                "iterations": [0, 0], "wall_seconds": 0.0}
    eps_in = float(solute_dielectric)
    eps_out = float(solvent_dielectric)
    if eps_in <= 0 or eps_out <= 0:
        raise ValueError("constantes dieléctricas inválidas")
    h = float(spacing_A)
    if h <= 0:
        raise ValueError("spacing_A debe ser > 0")
    kB_kcal = 0.001987204259 * float(temperature_K)
    kappa2 = 0.0
    if ionic_strength_M and ionic_strength_M > 0:
        lB = COULOMB_KCAL_A / (kB_kcal * eps_out)
        kappa2 = 8.0 * math.pi * lB * float(ionic_strength_M) * 6.02214076e-4
    kappa = math.sqrt(kappa2)
    debye = 1.0 / kappa if kappa > 0 else 0.0
    margin = max(float(margin_A), 2.0 * debye)
    lo = (pos - rad[:, None]).min(axis=0) - margin
    hi = (pos + rad[:, None]).max(axis=0) + margin
    n = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 3)
    if int(np.prod(n)) > int(max_grid_points):
        raise ValueError(
            f"rejilla PB demasiado grande: {n.tolist()} = {int(np.prod(n))} puntos "
            f"(máximo {max_grid_points}); aumenta pb_spacing_A o reduce el receptor")
    axes = [lo[i] + np.arange(n[i]) * h for i in range(3)]
    inside = np.zeros(n, dtype=bool)
    for c, r in zip(pos, rad):
        if r <= 0:
            continue
        i0 = np.maximum(np.floor((c - r - lo) / h).astype(int), 0)
        i1 = np.minimum(np.ceil((c + r - lo) / h).astype(int) + 1, n)
        sl = tuple(slice(i0[d], i1[d]) for d in range(3))
        if any(sl[d].stop <= sl[d].start for d in range(3)):
            continue
        gx = axes[0][sl[0]][:, None, None] - c[0]
        gy = axes[1][sl[1]][None, :, None] - c[1]
        gz = axes[2][sl[2]][None, None, :] - c[2]
        inside[sl] |= (gx * gx + gy * gy + gz * gz) <= r * r
    rho = np.zeros(n, dtype=float)
    for c, qc in zip(pos, q):
        if qc == 0:
            continue
        u = (c - lo) / h
        i0 = np.floor(u).astype(int)
        f = u - i0
        for dx in (0, 1):
            wx = f[0] if dx else 1.0 - f[0]
            ix = i0[0] + dx
            if ix < 0 or ix >= n[0]:
                continue
            for dy in (0, 1):
                wy = f[1] if dy else 1.0 - f[1]
                iy = i0[1] + dy
                if iy < 0 or iy >= n[1]:
                    continue
                for dz in (0, 1):
                    wz = f[2] if dz else 1.0 - f[2]
                    iz = i0[2] + dz
                    if iz < 0 or iz >= n[2]:
                        continue
                    rho[ix, iy, iz] += qc * wx * wy * wz
    rhs = 4.0 * math.pi * COULOMB_KCAL_A * rho / h
    ii, jj, kk = np.indices(tuple(int(x) for x in n))
    interior = np.zeros(tuple(int(x) for x in n), dtype=bool)
    interior[1:-1, 1:-1, 1:-1] = True
    red = ((ii + jj + kk) % 2 == 0) & interior
    black = ((ii + jj + kk) % 2 == 1) & interior
    del ii, jj, kk

    def face_weights(eps_map):
        ex = 2.0 * eps_map[:-1, :, :] * eps_map[1:, :, :] / (
            eps_map[:-1, :, :] + eps_map[1:, :, :])
        ey = 2.0 * eps_map[:, :-1, :] * eps_map[:, 1:, :] / (
            eps_map[:, :-1, :] + eps_map[:, 1:, :])
        ez = 2.0 * eps_map[:, :, :-1] * eps_map[:, :, 1:] / (
            eps_map[:, :, :-1] + eps_map[:, :, 1:])
        return ex, ey, ez

    def boundary_potential(eps_b: float, kap: float):
        phib = np.zeros(tuple(int(x) for x in n), dtype=float)
        faces = []
        for axis in range(3):
            for side in (0, 1):
                if axis == 0:
                    pts = np.stack([
                        np.full((n[1], n[2]), axes[0][side]),
                        np.tile(axes[1][:, None], (1, n[2])),
                        np.tile(axes[2][None, :], (n[1], 1))], axis=-1).reshape(-1, 3)
                elif axis == 1:
                    pts = np.stack([
                        np.tile(axes[0][:, None], (1, n[2])),
                        np.full((n[0], n[2]), axes[1][side]),
                        np.tile(axes[2][None, :], (n[0], 1))], axis=-1).reshape(-1, 3)
                else:
                    pts = np.stack([
                        np.tile(axes[0][:, None], (1, n[1])),
                        np.tile(axes[1][None, :], (n[0], 1)),
                        np.full((n[0], n[1]), axes[2][side])], axis=-1).reshape(-1, 3)
                faces.append((axis, side, pts))
        for axis, side, pts in faces:
            vals = np.zeros(len(pts), dtype=float)
            chunk = 512
            for start in range(0, len(pts), chunk):
                p = pts[start:start + chunk]
                d = np.linalg.norm(p[:, None, :] - pos[None, :, :], axis=2)
                d = np.maximum(d, 1.0e-9)
                if kap > 0:
                    vals[start:start + chunk] = np.sum(
                        COULOMB_KCAL_A * q[None, :] * np.exp(-kap * d) / (eps_b * d), axis=1)
                else:
                    vals[start:start + chunk] = np.sum(
                        COULOMB_KCAL_A * q[None, :] / (eps_b * d), axis=1)
            if axis == 0:
                phib[side, :, :] = vals.reshape(n[1], n[2])
            elif axis == 1:
                phib[:, side, :] = vals.reshape(n[0], n[2])
            else:
                phib[:, :, side] = vals.reshape(n[0], n[1])
        return phib

    def solve(eps_map, kappa2_map, eps_b, kap):
        ex, ey, ez = face_weights(eps_map)
        dx = np.zeros(tuple(int(x) for x in n), dtype=float)
        dy = np.zeros(tuple(int(x) for x in n), dtype=float)
        dz = np.zeros(tuple(int(x) for x in n), dtype=float)
        dx[:-1, :, :] += ex
        dx[1:, :, :] += ex
        dy[:, :-1, :] += ey
        dy[:, 1:, :] += ey
        dz[:, :, :-1] += ez
        dz[:, :, 1:] += ez
        diag = dx + dy + dz + eps_map * kappa2_map * h * h

        def neighbor_sum(phi):
            s = np.zeros_like(phi)
            s[:-1, :, :] += ex * phi[1:, :, :]
            s[1:, :, :] += ex * phi[:-1, :, :]
            s[:, :-1, :] += ey * phi[:, 1:, :]
            s[:, 1:, :] += ey * phi[:, :-1, :]
            s[:, :, :-1] += ez * phi[:, :, 1:]
            s[:, :, 1:] += ez * phi[:, :, :-1]
            return s

        phi = boundary_potential(eps_b, kap)
        converged = False
        md = float("inf")
        it = 0
        for it in range(int(max_iter)):
            md = 0.0
            for mask in (red, black):
                new = (neighbor_sum(phi) + rhs) / diag
                diff = new[mask] - phi[mask]
                if diff.size:
                    md = max(md, float(np.max(np.abs(diff))))
                phi[mask] += omega * diff
            if md < tol:
                converged = True
                break
        return phi, it + 1, md, converged

    t0 = time.time()
    eps_vac = np.full(tuple(int(x) for x in n), eps_in, dtype=float)
    phi_vac, it_v, md_v, conv_v = solve(
        eps_vac, np.zeros(tuple(int(x) for x in n), dtype=float), eps_in, 0.0)
    eps_sol = np.where(inside, eps_in, eps_out)
    kap_sol = np.where(inside, 0.0, kappa2)
    phi_sol, it_s, md_s, conv_s = solve(eps_sol, kap_sol, eps_out, kappa)

    def interp(phi):
        vals = np.zeros(len(pos), dtype=float)
        for idx, c in enumerate(pos):
            u = (c - lo) / h
            i0 = np.floor(u).astype(int)
            f = u - i0
            v = 0.0
            for dx in (0, 1):
                wx = f[0] if dx else 1.0 - f[0]
                ix = min(max(i0[0] + dx, 0), n[0] - 1)
                for dy in (0, 1):
                    wy = f[1] if dy else 1.0 - f[1]
                    iy = min(max(i0[1] + dy, 0), n[1] - 1)
                    for dz in (0, 1):
                        wz = f[2] if dz else 1.0 - f[2]
                        iz = min(max(i0[2] + dz, 0), n[2] - 1)
                        v += float(phi[ix, iy, iz]) * wx * wy * wz
            vals[idx] = v
        return vals

    phi_reac = interp(phi_sol) - interp(phi_vac)
    g_pol = 0.5 * float(np.dot(q, phi_reac))
    return {
        "polar_kcal_mol": g_pol,
        "grid": [int(x) for x in n],
        "spacing_A": h,
        "iterations": [int(it_v), int(it_s)],
        "max_delta": [float(md_v), float(md_s)],
        "converged": bool(conv_v and conv_s),
        "ionic_strength_M": float(ionic_strength_M),
        "solvent_dielectric": eps_out,
        "solute_dielectric": eps_in,
        "probe_radius_A": float(probe_radius_A),
        "wall_seconds": round(time.time() - t0, 2),
    }


def _lcpo_nonpolar_kcal(topology, xyz_A, platform_obj, platform_props) -> float:
    """LCPO nonpolar solvation energy (kcal/mol) with OpenMM."""
    import openmm as mm
    import openmm.unit as unit
    from openmm.app.internal import lcpo

    system = mm.System()
    for _ in topology.atoms():
        system.addParticle(1.0)
    lcpo.addLCPOForce(system, lcpo.getLCPOParamsTopology(topology), False)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform_obj, platform_props)
    context.setPositions(_positions_to_quantity(xyz_A, mm, unit))
    e = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    return float(e)


# ---------------------------------------------------------------------------
# QM/MM (MOPAC GPU library + OpenMM)
# ---------------------------------------------------------------------------

def _load_qmmm_backend():
    backend = resolve_qmmm_backend_dir()
    if not backend:
        raise RuntimeError(
            "No se encontró el backend QM/MM de mopac_gpu "
            "(openmm_mopac.py, mopac_qmmm_api.py...). Configura MOPAC_QMMM_DIR.")
    if backend not in sys.path:
        sys.path.insert(0, backend)
    import openmm_mopac  # type: ignore
    import mopac_qmmm_api  # type: ignore
    return openmm_mopac, mopac_qmmm_api


def _qm_vacuum_energy_kcal(mopac_api, libmopac: str, atomic_numbers, xyz_A,
                           charge: int, model: int = DEFAULT_QM_MODEL,
                           tolerance: float = DEFAULT_QM_TOLERANCE):
    """Return (PM7 heat of formation in kcal/mol, Mulliken charges of atoms).

    If a GPU-built libmopac fails to initialise a QM/MM session (some GPU/MOZYME
    edge cases), retry once on the CPU MOPAC path (MOPAC_NOGPU=1).  The QM region
    here is a small ligand, so the CPU path is fast.
    """
    global _MOPAC_CPU_FALLBACK
    import numpy as np
    last_exc = None
    for attempt in range(2):
        session = None
        try:
            session = mopac_api.QMSession(libmopac, list(atomic_numbers),
                                          np.asarray(xyz_A, float), charge=int(charge),
                                          model=int(model), tolerance=float(tolerance))
            heat, _gq, _gm = session.step(np.asarray(xyz_A, float),
                                          np.zeros((0, 3)), np.zeros(0))
            charges = [float(v) for v in np.asarray(session.qm_charges, float)]
            return float(heat), charges
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and _is_mopac_init_error(exc):
                os.environ["MOPAC_NOGPU"] = "1"
                _MOPAC_CPU_FALLBACK = True
                continue
            raise
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
    raise last_exc  # pragma: no cover


def _qmmm_complex_energy_kcal(openmm_mopac, mm, unit, system, topology,
                              positions, qm_indices, qm_charge: int,
                              libmopac: str, platform_obj, platform_props,
                              model: int = DEFAULT_QM_MODEL,
                              tolerance: float = DEFAULT_QM_TOLERANCE,
                              cutoff_margin_A: float = 4.0,
                              system_factory=None) -> dict[str, Any]:
    """Gas-phase QM/MM complex energy with all receptor MM point charges."""
    global _MOPAC_CPU_FALLBACK
    import numpy as np
    pos_A = np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)
    qm_idx = sorted(int(i) for i in qm_indices)
    qm_pos = pos_A[qm_idx]
    # Switching radius outside every QM...MM pair so that no protein charge
    # is switched off: single-point gas-phase QM/MM with full embedding.
    mm_xyz = np.delete(pos_A, qm_idx, axis=0)
    if len(mm_xyz):
        max_d = float(np.sqrt(((qm_pos[:, None, :] - mm_xyz[None, :, :]) ** 2).sum(-1)).max())
    else:
        max_d = 0.0
    ron = max_d + float(cutoff_margin_A)
    roff = ron + 2.0
    qmmm = None
    sys_use = system
    order = [system]
    if system_factory is not None:
        order.append(None)  # sentinel: build a fresh (unmodified) system on retry
    last_exc = None
    for attempt, candidate in enumerate(order):
        if candidate is None:
            sys_use = system_factory()
        else:
            sys_use = candidate
        try:
            qmmm = openmm_mopac.add_qmmm(
                sys_use, topology, positions, qm_idx, qm_charge=int(qm_charge),
                libmopac=libmopac, ron=ron, roff=roff, model=int(model),
                tolerance=float(tolerance), pme=False, pme_gpu=False)
            break
        except Exception as exc:
            last_exc = exc
            qmmm = None
            if _is_mopac_init_error(exc):
                os.environ["MOPAC_NOGPU"] = "1"
                _MOPAC_CPU_FALLBACK = True
                if system_factory is not None:
                    continue
            raise
    if qmmm is None:
        raise last_exc  # pragma: no cover
    try:
        context = mm.Context(sys_use, mm.VerletIntegrator(0.001), platform_obj, platform_props)
        context.setPositions(positions)
        state = context.getState(getEnergy=True)
        e_kj = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        return {
            "energy_kcal": float(e_kj) * KJ_TO_KCAL,
            "pm7_heat_kcal": float(qmmm.last.get("heat", float("nan"))),
            "n_mm_charges": int(qmmm.last.get("n_mm", 0)),
            "n_link_atoms": len(qmmm.region.links),
            "ron_A": ron,
            "roff_A": roff,
        }
    finally:
        # MOPAC's Fortran API keeps global arrays alive until finalize; close
        # the session so a later case in the same Python process can start a
        # fresh QMSession without "already allocated variable 'geo'".
        try:
            qmmm.session.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Minimization
# ---------------------------------------------------------------------------

def _make_positions_restraint(mm, unit, heavy_indices, xyz_A,
                              k_kj_mol_nm2: float):
    force = mm.CustomExternalForce(
        "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addGlobalParameter("k", float(k_kj_mol_nm2))
    for pname in ("x0", "y0", "z0"):
        force.addPerParticleParameter(pname)
    for idx in heavy_indices:
        x, y, z = xyz_A[idx]
        force.addParticle(int(idx), [float(x) / 10.0, float(y) / 10.0, float(z) / 10.0])
    return force


def _minimize_complex(ff, topology, xyz_A, charges, params, mm, app, unit,
                      platform_obj, platform_props, *,
                      max_iterations: int, restraint_k: float,
                      solvent_dielectric: float, solute_dielectric: float,
                      ionic_strength_M: float, cutoff_nm: float = 1.2) -> dict[str, Any]:
    from openmm.app.internal.customgbforces import GBSAOBC2Force
    import numpy as np

    if max_iterations <= 0:
        return {"performed": False, "xyz_A": xyz_A, "energy_before_kcal": None,
                "energy_after_kcal": None, "wall_seconds": 0.0,
                "restraint_k": float(restraint_k)}
    system = ff.createSystem(topology, nonbondedMethod=app.CutoffNonPeriodic,
                             nonbondedCutoff=cutoff_nm * unit.nanometer,
                             constraints=None)
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    gb = GBSAOBC2Force(
        solventDielectric=float(solvent_dielectric),
        soluteDielectric=float(solute_dielectric), SA="ACE",
        cutoff=cutoff_nm, kappa=_kappa_nm_inv(ionic_strength_M))
    # OpenMM CUDA requires every nonbonded force to agree on cutoffs; match
    # the CutoffNonPeriodic settings of the MM NonbondedForce.
    gb.setNonbondedMethod(mm.CustomGBForce.CutoffNonPeriodic)
    gb.setCutoffDistance(float(cutoff_nm) * unit.nanometer)
    for i in range(topology.getNumAtoms()):
        q = nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        gb.addParticle([float(q), float(params[i][0]), float(params[i][1])])
    gb.finalize()
    system.addForce(gb)
    if restraint_k and restraint_k > 0:
        heavy = [a.index for a in topology.atoms()
                 if a.element is not None and a.element.symbol != "H"]
        system.addForce(_make_positions_restraint(
            mm, unit, heavy, xyz_A, float(restraint_k)))
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform_obj, platform_props)
    context.setPositions(_positions_to_quantity(xyz_A, mm, unit))
    e0 = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    t0 = time.time()
    try:
        mm.LocalEnergyMinimizer.minimize(
            context, tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=int(max_iterations))
        state = context.getState(getPositions=True, getEnergy=True)
        xyz_opt = np.array(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom),
                           dtype=float)
        e1 = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        ok = bool(np.all(np.isfinite(xyz_opt)))
        error = "" if ok else "geometría no finita tras minimización"
    except Exception as exc:
        xyz_opt = np.asarray(xyz_A, dtype=float)
        e1 = None
        ok = False
        error = str(exc)
    return {
        "performed": True,
        "ok": ok,
        "error": error,
        "xyz_A": xyz_opt if ok else xyz_A,
        "energy_before_kcal": float(e0),
        "energy_after_kcal": float(e1) if e1 is not None else None,
        "wall_seconds": round(time.time() - t0, 2),
        "max_iterations": int(max_iterations),
        "restraint_k": float(restraint_k),
        "cutoff_nm": float(cutoff_nm),
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _read_ligand_charge(rd: Path, pose_rank: int) -> int:
    try:
        conformer = _pose_conformer(rd, pose_rank)
    except Exception:
        conformer = 0
    try:
        return int(_ligand_charge(rd, conformer))
    except Exception:
        return 0


def _normalize_mode(mode: str) -> str:
    m = (mode or "gbsa").strip().lower().replace("_", "-")
    if m in ("gb", "gbsa", "gbsa-only"):
        return "gbsa"
    if m in ("pb", "pbsa", "pbsa-only"):
        return "pbsa"
    if m in ("both", "gbsa+pbsa", "pbsa+gbsa"):
        return "both"
    raise ValueError("mode debe ser 'gbsa', 'pbsa' o 'both'")


def compute_pose_qmmm_energy(
    run_dir: str | os.PathLike[str],
    pose_rank: int = 1,
    *,
    mode: str = "gbsa",
    platform: str = "auto",
    require_gpu: bool = False,
    libmopac: str = "",
    receptor_pdb: str = "",
    ligand_charge: int | None = None,
    ph: float = DEFAULT_PH,
    ligand_forcefield: str = "auto",
    ligand_charge_model: str = "pm7",
    qm_model: int = DEFAULT_QM_MODEL,
    qm_tolerance: float = DEFAULT_QM_TOLERANCE,
    minimize: bool = True,
    minimize_max_iterations: int = 100,
    minimize_restraint_k: float = DEFAULT_MIN_RESTRAINT_K,
    solvent_dielectric: float = DEFAULT_SOLVENT_DIELECTRIC,
    solute_dielectric: float = DEFAULT_SOLUTE_DIELECTRIC,
    ionic_strength_M: float = DEFAULT_IONIC_STRENGTH_M,
    temperature_K: float = DEFAULT_TEMPERATURE_K,
    pb_spacing_A: float = DEFAULT_PB_SPACING_A,
    pb_margin_A: float = DEFAULT_PB_MARGIN_A,
    pb_probe_radius_A: float = DEFAULT_PB_PROBE_A,
    pb_max_iter: int = DEFAULT_PB_MAX_ITER,
    pb_tol: float = DEFAULT_PB_TOL,
    progress: Callable[[str], None] | None = None,
    use_cache: bool = True,
    save_structures: bool = True,
) -> dict[str, Any]:
    """Compute an optional single-pose QM/MM-GBSA/PBSA binding energy."""
    mode = _normalize_mode(mode)
    lcm = str(ligand_charge_model or "pm7").strip().lower()
    if lcm not in ("pm7", "mm"):
        raise ValueError("ligand_charge_model debe ser 'pm7' o 'mm'")
    ligand_charge_model = lcm
    rd = Path(str(run_dir)).expanduser()
    pose_rank = int(pose_rank)
    pose_pdb = rd / "results" / "top_poses" / f"top_{pose_rank}.pdb"
    if not pose_pdb.is_file():
        raise FileNotFoundError(f"pose no encontrada: {pose_pdb}")
    rec = (Path(receptor_pdb).expanduser() if receptor_pdb else
           rd / "reference" / "protein_clean.pdb")
    if not rec.is_file():
        alt = rd / "reference" / "protein_h.pdb"
        if alt.is_file():
            rec = alt
        else:
            raise FileNotFoundError(f"receptor no encontrado: {rec}")

    def notify(msg: str) -> None:
        if progress is not None:
            try:
                progress(str(msg))
            except Exception:
                pass

    env = check_qmmm_environment(lib_path=libmopac, platform=platform,
                                 require_gpu=require_gpu)
    if not env["ok"]:
        raise RuntimeError(
            "QM/MM-GBSA/PBSA no disponible: faltan " + ", ".join(env["missing"])
            + ". Instala OpenMM/OpenMMForceFields/OpenFF/RDKit/PDBFixer y "
              "compila libmopac (mopac_gpu).")
    lib = env["libmopac"]

    work_dir = rd / "qmmm_energy" / f"pose_{pose_rank:02d}"
    json_path = rd / "qmmm_energy" / f"pose_{pose_rank:02d}.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    charges_file = rd / "ligand" / f"qm_lig_{_pose_conformer(rd, pose_rank):02d}" / "lig.mop"
    sidecar_sdf = pose_pdb.with_suffix(".sdf")
    newest = max(pose_pdb.stat().st_mtime, rec.stat().st_mtime,
                 charges_file.stat().st_mtime if charges_file.is_file() else 0.0,
                 sidecar_sdf.stat().st_mtime if sidecar_sdf.is_file() else 0.0)
    cache_key = {
        "mode": mode, "qm_model": int(qm_model),
        "qm_tolerance": float(qm_tolerance),
        "minimize": bool(minimize),
        "minimize_max_iterations": int(minimize_max_iterations),
        "minimize_restraint_k": float(minimize_restraint_k),
        "solvent_dielectric": float(solvent_dielectric),
        "solute_dielectric": float(solute_dielectric),
        "ionic_strength_M": float(ionic_strength_M),
        "temperature_K": float(temperature_K),
        "pb_spacing_A": float(pb_spacing_A),
        "pb_margin_A": float(pb_margin_A),
        "pb_probe_radius_A": float(pb_probe_radius_A),
        "ph": float(ph), "ligand_forcefield": ligand_forcefield,
        "ligand_charge_model": ligand_charge_model,
        "ligand_charge": ligand_charge,
        "sidecar_sdf": sidecar_sdf.is_file(),
        "receptor_pdb": str(rec),
        "libmopac": lib,
    }
    if use_cache and json_path.is_file():
        try:
            cached = json.loads(json_path.read_text(encoding="utf-8"))
            if (cached.get("ok") and cached.get("cache_version") == CACHE_VERSION
                    and cached.get("cache_key") == cache_key
                    and json_path.stat().st_mtime >= newest - 1e-6):
                cached["json_path"] = str(json_path)
                cached["cached"] = True
                notify("resultado QM/MM recuperado de caché")
                return cached
        except (OSError, ValueError, TypeError, KeyError):
            pass

    t_start = time.time()
    # Lazy scientific imports (after environment check).
    import numpy as np
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit
    from openmm.app.internal.customgbforces import GBSAOBC2Force

    openmm_mopac, mopac_api = _load_qmmm_backend()
    notify(f"preparando sistema para pose {pose_rank} ({mode.upper()})")
    if ligand_charge is not None:
        q_lig = int(ligand_charge)
    elif sidecar_sdf.is_file():
        q_lig = 0
        try:
            from rdkit import Chem as _Chem
            _m = _Chem.MolFromMolFile(str(sidecar_sdf), removeHs=False, sanitize=True)
            if _m is not None:
                q_lig = int(_Chem.GetFormalCharge(_m))
            else:
                q_lig = _read_ligand_charge(rd, pose_rank)
        except Exception:
            q_lig = _read_ligand_charge(rd, pose_rank)
    else:
        q_lig = _read_ligand_charge(rd, pose_rank)
    ligand_mol, ligand_info = _prepare_rdkit_ligand(pose_pdb, q_lig)
    # Use OpenMM topology built from RDKit mol (atom order preserved).
    lig_top, lig_pos_q, lig_xyz = _ligand_topology_from_mol(ligand_mol, app)
    n_lig = ligand_mol.GetNumAtoms()
    notify("reparando/añadiendo hidrógenos a la proteína (PDBFixer/Amber14)")
    pmod, protein_info, warnings = _prepare_protein(rec, ph=ph)
    n_prot = pmod.topology.getNumAtoms()
    full_mod = app.Modeller(pmod.topology, pmod.positions)
    full_mod.add(lig_top, lig_pos_q)
    full_top = full_mod.topology
    full_pos = full_mod.positions
    full_xyz = np.array(full_pos.value_in_unit(unit.angstrom), dtype=float)
    lig_indices = list(range(n_prot, n_prot + n_lig))
    if len(lig_indices) != n_lig:
        raise RuntimeError("desalineación al añadir el ligando a la topología")
    notify(f"sistema: {n_prot} átomos proteína + {n_lig} ligando")

    notify("parametrizando ligando (GAFF2/AM1-BCC o SMIRNOFF/MMFF94)")
    ff, ligand_ff_name, lig_warnings = _build_ligand_forcefield(
        full_top, ligand_mol, mm, app, ligand_forcefield)
    warnings.extend(lig_warnings)
    plat_name, plat_obj, plat_props = _choose_platform(mm, platform, require_gpu)
    # Charges + OBC2 radii from the full system.
    mm_system = ff.createSystem(full_top, nonbondedMethod=app.NoCutoff,
                                constraints=None)
    nb = [f for f in mm_system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    charges = np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                        for i in range(full_top.getNumAtoms())], dtype=float)
    params = GBSAOBC2Force.getStandardParameters(full_top)
    mm_lig_charge = float(charges[lig_indices].sum())
    if abs(mm_lig_charge - ligand_info["formal_charge"]) > 0.05:
        warnings.append(
            f"carga MM del ligando ({mm_lig_charge:.3f}) difiere de la carga formal "
            f"({ligand_info['formal_charge']})")
    if save_structures:
        try:
            with (work_dir / "prepared_complex.pdb").open("w") as fh:
                app.PDBFile.writeFile(full_top, full_pos, fh, keepIds=True)
        except Exception as exc:
            warnings.append(f"no se pudo escribir prepared_complex.pdb: {exc}")

    # Optional minimization in MM + GBSA with weak heavy-atom restraints.
    min_info: dict[str, Any] = {"performed": False, "wall_seconds": 0.0}
    xyz_opt = full_xyz.copy()
    if minimize and minimize_max_iterations > 0:
        notify(f"minimizando complejo MM+GBSA ({minimize_max_iterations} iter max)")
        min_info = _minimize_complex(
            ff, full_top, full_xyz, charges, params, mm, app, unit,
            plat_obj, plat_props, max_iterations=minimize_max_iterations,
            restraint_k=minimize_restraint_k,
            solvent_dielectric=solvent_dielectric,
            solute_dielectric=solute_dielectric,
            ionic_strength_M=ionic_strength_M)
        if min_info.get("ok"):
            xyz_opt = np.asarray(min_info.pop("xyz_A"), dtype=float)
            # Ligand heavy-atom RMSD from input pose (sanity check).
            heavy = [i for i in range(n_lig)
                     if ligand_mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
            if heavy:
                a = full_xyz[lig_indices][heavy]
                b = xyz_opt[lig_indices][heavy]
                rmsd = float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))
                min_info["ligand_heavy_rmsd_A"] = rmsd
                if rmsd > 1.0:
                    warnings.append(
                        f"RMSD de átomos pesados del ligando tras minimizar = {rmsd:.2f} Å")
        else:
            min_info.pop("xyz_A", None)
            warnings.append("minimización falló; se usan las coordenadas de la pose: "
                            + str(min_info.get("error", "")))
            xyz_opt = full_xyz.copy()
    elif minimize:
        notify("minimización desactivada (max_iterations=0)")

    # Fresh system for the gas-phase charge arrays and QM/MM evaluation.
    notify("evaluando energías QM/MM en gas (PM7 embebido en cargas MM)")
    mm_system_final = ff.createSystem(full_top, nonbondedMethod=app.NoCutoff,
                                      constraints=None)
    nb_final = [f for f in mm_system_final.getForces()
                if isinstance(f, mm.NonbondedForce)][0]
    charges_final = np.array(
        [nb_final.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
         for i in range(full_top.getNumAtoms())], dtype=float)
    # QM ligand in vacuum (same PM7 model/tolerance)
    lig_numbers = [int(a.GetAtomicNum()) for a in ligand_mol.GetAtoms()]
    lig_xyz_opt = xyz_opt[lig_indices]
    e_lig_gas, pm7_lig_charges_list = _qm_vacuum_energy_kcal(
        mopac_api, lib, lig_numbers, lig_xyz_opt,
        charge=ligand_info["formal_charge"], model=qm_model, tolerance=qm_tolerance)
    pm7_lig_charges = np.asarray(pm7_lig_charges_list, dtype=float)
    if len(pm7_lig_charges) != n_lig:
        raise RuntimeError(
            f"MOPAC devolvió {len(pm7_lig_charges)} cargas PM7 para {n_lig} átomos del ligando")
    charges_solv = charges_final.copy()
    if ligand_charge_model == "pm7":
        charges_solv[lig_indices] = pm7_lig_charges
    # Receptor MM gas energy (same ff, same coordinates)
    prot_system = ff.createSystem(pmod.topology, nonbondedMethod=app.NoCutoff,
                                  constraints=None)
    prot_ctx = mm.Context(prot_system, mm.VerletIntegrator(0.001), plat_obj, plat_props)
    prot_ctx.setPositions(_positions_to_quantity(xyz_opt[:n_prot], mm, unit))
    e_prot_gas = float(
        prot_ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole)) * KJ_TO_KCAL
    # Complex QM/MM gas energy
    full_pos_opt = _positions_to_quantity(xyz_opt, mm, unit)
    qmmm_res = _qmmm_complex_energy_kcal(
        openmm_mopac, mm, unit, mm_system_final, full_top, full_pos_opt,
        lig_indices, ligand_info["formal_charge"], lib, plat_obj, plat_props,
        model=qm_model, tolerance=qm_tolerance,
        system_factory=lambda: ff.createSystem(full_top, nonbondedMethod=app.NoCutoff,
                                               constraints=None))
    e_int = float(qmmm_res["energy_kcal"] - e_lig_gas - e_prot_gas)
    if not math.isfinite(e_int):
        raise RuntimeError("energía de interacción QM/MM no finita")

    if _MOPAC_CPU_FALLBACK:
        warnings.append(
            "MOPAC QM/MM GPU no pudo iniciar una sesión; se usó el respaldo CPU "
            "de MOPAC (MOPAC_NOGPU=1) para el QM/MM de ligando pequeño.")
    components: dict[str, Any] = {
        "e_qmmm_complex_gas_kcal_mol": float(qmmm_res["energy_kcal"]),
        "e_ligand_qm_gas_kcal_mol": float(e_lig_gas),
        "e_receptor_mm_gas_kcal_mol": float(e_prot_gas),
        "e_interaction_gas_kcal_mol": e_int,
        "qm_mm_embedding": {
            "pm7_heat_kcal_mol": qmmm_res["pm7_heat_kcal"],
            "n_mm_charges": qmmm_res["n_mm_charges"],
            "n_link_atoms": qmmm_res["n_link_atoms"],
            "ron_A": qmmm_res["ron_A"], "roff_A": qmmm_res["roff_A"],
            "mopac_backend": "cpu-fallback" if _MOPAC_CPU_FALLBACK else "gpu-if-available",
        },
        "ligand_charges": {
            "model": ligand_charge_model,
            "pm7_mulliken_sum_e": float(pm7_lig_charges.sum()),
            "pm7_mulliken_charges_e": [float(v) for v in pm7_lig_charges],
            "mm_charge_sum_e": float(charges_final[lig_indices].sum()),
        },
    }
    summary: dict[str, Any] = {
        "delta_e_interaction_gas_kcal_mol": e_int,
        "solvation_mode": mode,
        "delta_g_solv_gbsa_kcal_mol": None,
        "delta_g_qmmm_gbsa_kcal_mol": None,
        "delta_g_solv_pbsa_kcal_mol": None,
        "delta_g_qmmm_pbsa_kcal_mol": None,
        "delta_g_kcal_mol": None,
        "delta_g_model": "",
        "t_delta_s_included": False,
        "qm_method": "PM7",
        "qm_region": "ligand",
        "ligand_charge_model": ligand_charge_model,
        "n_qm_atoms": int(n_lig),
        "n_receptor_atoms": int(n_prot),
    }

    # ---------------- GBSA ----------------
    if mode in ("gbsa", "both"):
        notify("evaluando solvatación GBSA (OBC2/ACE) de complejo, receptor y ligando")
        g_c = _gbsa_energy_kcal(
            charges_solv, params, xyz_opt, plat_obj, plat_props,
            solvent_dielectric=solvent_dielectric,
            solute_dielectric=solute_dielectric,
            ionic_strength_M=ionic_strength_M)
        g_r = _gbsa_energy_kcal(
            charges_solv[:n_prot], params[:n_prot], xyz_opt[:n_prot],
            plat_obj, plat_props, solvent_dielectric=solvent_dielectric,
            solute_dielectric=solute_dielectric,
            ionic_strength_M=ionic_strength_M)
        g_l = _gbsa_energy_kcal(
            charges_solv[n_prot:], params[n_prot:], xyz_opt[n_prot:],
            plat_obj, plat_props, solvent_dielectric=solvent_dielectric,
            solute_dielectric=solute_dielectric,
            ionic_strength_M=ionic_strength_M)
        dg_solv = float(g_c - g_r - g_l)
        dg_bind = float(e_int + dg_solv)
        components["gbsa"] = {
            "model": "OpenMM OBC2/ACE (igb=5)",
            "complex_kcal_mol": float(g_c),
            "receptor_kcal_mol": float(g_r),
            "ligand_kcal_mol": float(g_l),
            "delta_g_solv_kcal_mol": dg_solv,
        }
        summary["delta_g_solv_gbsa_kcal_mol"] = dg_solv
        summary["delta_g_qmmm_gbsa_kcal_mol"] = dg_bind
        if mode == "gbsa":
            summary["delta_g_kcal_mol"] = dg_bind
            summary["delta_g_model"] = (
                f"QM/MM-GBSA (PM7/ff14SB/{ligand_ff_name}-OBC2, "
                f"cargas ligando {ligand_charge_model}, sin entropía)")

    # ---------------- PBSA ----------------
    if mode in ("pbsa", "both"):
        notify("evaluando solvatación PBSA (PB linealizado + LCPO)")
        radii_A = params[:, 0].astype(float) * 10.0
        pb_results: dict[str, Any] = {}
        for label, sl, topo in (
                ("complex", slice(None), full_top),
                ("receptor", slice(0, n_prot), pmod.topology),
                ("ligand", slice(n_prot, None), lig_top)):
            xyz_sub = xyz_opt[sl]
            q_sub = charges_solv[sl]
            rad_sub = radii_A[sl]
            pb = solve_linear_pb(
                xyz_sub, q_sub, rad_sub, spacing_A=pb_spacing_A,
                margin_A=pb_margin_A, solvent_dielectric=solvent_dielectric,
                solute_dielectric=solute_dielectric,
                ionic_strength_M=ionic_strength_M, temperature_K=temperature_K,
                probe_radius_A=pb_probe_radius_A, max_iter=pb_max_iter,
                tol=pb_tol)
            if not pb.get("converged", True):
                warnings.append(
                    f"PB linealizado no convergió para {label} "
                    f"(max|Δφ|={max(pb.get('max_delta', [0])):.2e})")
            nonpolar = _lcpo_nonpolar_kcal(topo, xyz_sub, plat_obj, plat_props)
            pb_results[label] = {
                "polar_kcal_mol": float(pb["polar_kcal_mol"]),
                "nonpolar_kcal_mol": float(nonpolar),
                "total_kcal_mol": float(pb["polar_kcal_mol"] + nonpolar),
                "grid": pb["grid"], "iterations": pb["iterations"],
                "converged": bool(pb["converged"]),
                "wall_seconds": pb["wall_seconds"],
            }
        dg_pb_pol = float(pb_results["complex"]["polar_kcal_mol"]
                          - pb_results["receptor"]["polar_kcal_mol"]
                          - pb_results["ligand"]["polar_kcal_mol"])
        dg_pb_nonpol = float(pb_results["complex"]["nonpolar_kcal_mol"]
                             - pb_results["receptor"]["nonpolar_kcal_mol"]
                             - pb_results["ligand"]["nonpolar_kcal_mol"])
        dg_pb_total = float(pb_results["complex"]["total_kcal_mol"]
                            - pb_results["receptor"]["total_kcal_mol"]
                            - pb_results["ligand"]["total_kcal_mol"])
        dg_bind_pb = float(e_int + dg_pb_total)
        components["pbsa"] = {
            "model": ("Poisson-Boltzmann linealizado (diferencias finitas, "
                      f"h={pb_spacing_A} Å) + LCPO"),
            "complex": pb_results["complex"],
            "receptor": pb_results["receptor"],
            "ligand": pb_results["ligand"],
            "delta_g_solv_polar_kcal_mol": dg_pb_pol,
            "delta_g_solv_nonpolar_kcal_mol": dg_pb_nonpol,
            "delta_g_solv_kcal_mol": dg_pb_total,
        }
        summary["delta_g_solv_pbsa_kcal_mol"] = dg_pb_total
        summary["delta_g_qmmm_pbsa_kcal_mol"] = dg_bind_pb
        if mode == "pbsa":
            summary["delta_g_kcal_mol"] = dg_bind_pb
            summary["delta_g_model"] = (
                f"QM/MM-PBSA (PM7/ff14SB/{ligand_ff_name}-PB, "
                f"cargas ligando {ligand_charge_model}, sin entropía)")
        elif mode == "both":
            # For convenience keep GBSA as the preferred headline value and
            # expose PBSA alongside it.
            summary["delta_g_kcal_mol"] = summary.get("delta_g_qmmm_gbsa_kcal_mol")
            summary["delta_g_model"] = (
                f"QM/MM-GBSA/PBSA (PM7/ff14SB/{ligand_ff_name}, "
                f"cargas ligando {ligand_charge_model}, sin entropía; headline = GBSA)")

    note = (
        "Energía de unión QM/MM (PM7 sobre el ligando embebido en cargas MM "
        "del receptor; por defecto las cargas parciales del ligando en GBSA/PBSA "
        "son Mulliken PM7 del propio MOPAC, o del campo de fuerza con "
        "ligand_charge_model='mm') + solvatación implícita; punto final sobre una sola "
        "geometría, sin entropía configuracional/traslacional/rotacional ni "
        "término vibracional. El valor es una estimación de punto final, no "
        "una afinidad absoluta calibrada. PBSA usa un solver PB linealizado "
        "propio (malla de diferencias finitas) y LCPO para el término no polar.")
    result = {
        "ok": True,
        "cache_version": CACHE_VERSION,
        "cache_key": cache_key,
        "run_dir": str(rd),
        "pose_rank": pose_rank,
        "pose_pdb": str(pose_pdb),
        "receptor_pdb": str(rec),
        "work_dir": str(work_dir),
        "method": "QM/MM-GBSA/PBSA",
        "mode": mode,
        "platform": plat_name,
        "libmopac": lib,
        "qm_model": int(qm_model),
        "qm_tolerance": float(qm_tolerance),
        "qm_method": "PM7",
        "ligand_forcefield": ligand_ff_name,
        "ligand_charge_model": ligand_charge_model,
        "protein_forcefield": "Amber14/ff14SB",
        "ligand_prep": ligand_info,
        "protein_prep": protein_info,
        "minimization": min_info,
        "components": components,
        "summary": summary,
        "warnings": warnings,
        "note": note,
        "environment": {k: env.get(k) for k in (
            "openmm_version", "platform_selected", "gpu_available",
            "antechamber", "libmopac_kind")},
        "wall_seconds": round(time.time() - t_start, 2),
    }
    if save_structures and min_info.get("performed") and min_info.get("ok"):
        try:
            with (work_dir / "minimized_complex.pdb").open("w") as fh:
                app.PDBFile.writeFile(full_top, full_pos_opt, fh, keepIds=True)
        except Exception as exc:
            warnings.append(f"no se pudo escribir minimized_complex.pdb: {exc}")
    result["json_path"] = str(json_path)
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    notify("cálculo QM/MM-GBSA/PBSA terminado")
    return result


def format_qmmm_summary(result: dict[str, Any]) -> str:
    """Compact Spanish summary for CLI / ChimeraX status label."""
    s = result.get("summary", {})
    mode = result.get("mode", s.get("solvation_mode", "gbsa"))
    parts: list[str] = []
    e_int = s.get("delta_e_interaction_gas_kcal_mol")
    if e_int is not None:
        parts.append(f"ΔE_int(gas) = {float(e_int):.2f} kcal/mol")
    if s.get("delta_g_qmmm_gbsa_kcal_mol") is not None:
        parts.append(f"ΔG_QM/MM-GBSA ≈ {float(s['delta_g_qmmm_gbsa_kcal_mol']):.2f} kcal/mol")
    if s.get("delta_g_qmmm_pbsa_kcal_mol") is not None:
        parts.append(f"ΔG_QM/MM-PBSA ≈ {float(s['delta_g_qmmm_pbsa_kcal_mol']):.2f} kcal/mol")
    parts.append("sin entropía")
    if mode == "both" and s.get("delta_g_solv_gbsa_kcal_mol") is not None:
        parts.append(f"ΔΔG_solv GB = {float(s['delta_g_solv_gbsa_kcal_mol']):+.2f}")
    return " · ".join(parts)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--pose", type=int, default=1, help="rank de la pose top-k")
    ap.add_argument("--mode", default="gbsa", choices=["gbsa", "pbsa", "both"])
    ap.add_argument("--platform", default="auto",
                    help="plataforma OpenMM: auto (CUDA si existe), CUDA, OpenCL, CPU")
    ap.add_argument("--gpu", action="store_true", help="exigir plataforma CUDA")
    ap.add_argument("--libmopac", default=os.environ.get("MOPAC_LIBMOPAC", ""))
    ap.add_argument("--receptor", default="", help="PDB del receptor (por defecto reference/protein_clean.pdb)")
    ap.add_argument("--ligand-charge", type=int, default=None)
    ap.add_argument("--ph", type=float, default=DEFAULT_PH)
    ap.add_argument("--ligand-forcefield", default="auto",
                    choices=["auto", "gaff", "smirnoff"])
    ap.add_argument("--ligand-charge-model", default="pm7", choices=["pm7", "mm"],
                    help="cargas parciales del ligando en GBSA/PBSA: PM7 Mulliken (defecto) o del force field")
    ap.add_argument("--qm-model", type=int, default=DEFAULT_QM_MODEL)
    ap.add_argument("--qm-tolerance", type=float, default=DEFAULT_QM_TOLERANCE)
    ap.add_argument("--no-minimize", action="store_true")
    ap.add_argument("--min-iterations", type=int, default=100)
    ap.add_argument("--min-restraint", type=float, default=DEFAULT_MIN_RESTRAINT_K)
    ap.add_argument("--ionic-strength", type=float, default=DEFAULT_IONIC_STRENGTH_M)
    ap.add_argument("--pb-spacing", type=float, default=DEFAULT_PB_SPACING_A)
    ap.add_argument("--pb-margin", type=float, default=DEFAULT_PB_MARGIN_A)
    ap.add_argument("--pb-max-iter", type=int, default=DEFAULT_PB_MAX_ITER)
    ap.add_argument("--pb-tol", type=float, default=DEFAULT_PB_TOL)
    ap.add_argument("--force", action="store_true", help="ignorar caché JSON")
    ap.add_argument("--check", action="store_true", help="solo comprobar entorno")
    args = ap.parse_args(argv)
    if args.check:
        env = check_qmmm_environment(args.libmopac, args.platform, args.gpu)
        print(json.dumps(env, indent=2, ensure_ascii=False))
        return 0 if env.get("ok") else 1
    if not args.run_dir:
        ap.error("run_dir es obligatorio (o usa --check)")
    try:
        res = compute_pose_qmmm_energy(
            args.run_dir, pose_rank=args.pose, mode=args.mode,
            platform=args.platform, require_gpu=args.gpu,
            libmopac=args.libmopac, receptor_pdb=args.receptor,
            ligand_charge=args.ligand_charge, ph=args.ph,
            ligand_forcefield=args.ligand_forcefield,
            ligand_charge_model=args.ligand_charge_model,
            qm_model=args.qm_model, qm_tolerance=args.qm_tolerance,
            minimize=not args.no_minimize, minimize_max_iterations=args.min_iterations,
            minimize_restraint_k=args.min_restraint,
            ionic_strength_M=args.ionic_strength,
            pb_spacing_A=args.pb_spacing, pb_margin_A=args.pb_margin,
            pb_max_iter=args.pb_max_iter, pb_tol=args.pb_tol,
            progress=lambda m: print(f"[QMMM] {m}", flush=True),
            use_cache=not args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(format_qmmm_summary(res))
    s = res["summary"]
    print(f"  ΔE_int(gas) = {s['delta_e_interaction_gas_kcal_mol']:.2f} kcal/mol")
    if s.get("delta_g_solv_gbsa_kcal_mol") is not None:
        print(f"  ΔΔG_solv(GBSA) = {s['delta_g_solv_gbsa_kcal_mol']:+.2f} kcal/mol")
    if s.get("delta_g_solv_pbsa_kcal_mol") is not None:
        print(f"  ΔΔG_solv(PBSA) = {s['delta_g_solv_pbsa_kcal_mol']:+.2f} kcal/mol")
    for w in res.get("warnings", []):
        print(f"  aviso: {w}")
    print(f"JSON: {res['json_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
