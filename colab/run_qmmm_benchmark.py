#!/usr/bin/env python3
"""Resume-safe CASF-2016 QM/MM-GBSA/PBSA benchmark runner for Colab.

Runs inside the QM/MM conda environment (OpenMM + openmmforcefields + RDKit +
PDBFixer + AmberTools + OpenBabel).  For each PDB id in ``--cases-file`` it
builds a minimal EDensityDock run directory from the GPU input bundle:

    reference/protein_clean.pdb
    results/top_poses/top_1.pdb   <- ligand/ligand_ph74.pdb (crystal pose, pH 7.4)
    results/top_poses/top_1.sdf   <- OpenBabel bond-order sidecar (validated by RDKit)

and calls qmmm_energy.compute_pose_qmmm_energy (PM7 QM/MM + GBSA and/or PBSA).
Per-case JSON is written to --results and survives Colab disconnects; existing
successful cases are skipped unless --force is given.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Colab sets MPLBACKEND to the Jupyter inline backend, which does not exist
# inside the isolated conda environment; force Agg before any import.
os.environ["MPLBACKEND"] = "Agg"

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qmmm_energy  # noqa: E402


def _find_obabel() -> str:
    cands = [shutil.which("obabel")]
    for p in (Path(sys.prefix) / "bin" / "obabel",
              Path(sys.executable).resolve().parent / "obabel"):
        cands.append(str(p))
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    return ""


def _strip_for_json(obj):
    """Recursively convert numpy scalars/arrays to JSON-safe values."""
    try:
        import numpy as np
    except Exception:
        np = None
    if isinstance(obj, dict):
        return {str(k): _strip_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_for_json(v) for v in obj]
    if np is not None:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


class LigandPrepError(RuntimeError):
    pass


def prepare_case_dir(inputs: Path, pdb: str, work_root: Path,
                     ligand_mode: str, obabel: str) -> Path:
    case = inputs / "cases" / pdb
    prot_src = case / "reference" / "protein_clean.pdb"
    if ligand_mode == "ph74":
        lig_src = case / "ligand" / "ligand_ph74.pdb"
    elif ligand_mode == "crystal":
        lig_src = case / "ligand" / "conformer_00.pdb"
    else:
        raise ValueError(f"ligand_mode desconocido: {ligand_mode}")
    if not prot_src.is_file():
        raise FileNotFoundError(f"falta {prot_src}")
    if not lig_src.is_file():
        raise FileNotFoundError(f"falta {lig_src}")
    rd = work_root / pdb
    if rd.exists():
        shutil.rmtree(rd, ignore_errors=True)
    (rd / "reference").mkdir(parents=True, exist_ok=True)
    (rd / "results" / "top_poses").mkdir(parents=True, exist_ok=True)
    shutil.copy2(prot_src, rd / "reference" / "protein_clean.pdb")
    pose = rd / "results" / "top_poses" / "top_1.pdb"
    shutil.copy2(lig_src, pose)
    if not obabel:
        raise LigandPrepError("OpenBabel no está disponible en el entorno")
    sdf = pose.with_suffix(".sdf")
    try:
        proc = subprocess.run(
            [obabel, "-ipdb", str(pose), "-osdf", "-O", str(sdf)],
            capture_output=True, text=True, timeout=180)
    except Exception as exc:
        raise LigandPrepError(f"obabel falló: {exc}") from exc
    if proc.returncode != 0 or not sdf.is_file() or sdf.stat().st_size == 0:
        raise LigandPrepError(
            "obabel no generó SDF: " + (proc.stderr or proc.stdout or "")[-400:])
    try:
        from rdkit import Chem
        mol = Chem.MolFromMolFile(str(sdf), removeHs=False, sanitize=True)
    except Exception as exc:
        raise LigandPrepError(f"RDKit no pudo leer el SDF: {exc}") from exc
    if mol is None or mol.GetNumAtoms() == 0:
        raise LigandPrepError(
            "RDKit no pudo sanitizar el ligando (valencia/órdenes de enlace)")
    return rd


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_strip_for_json(data), indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="bundle extraído con manifest.csv y cases/")
    ap.add_argument("--results", required=True, help="directorio de resultados (Drive)")
    ap.add_argument("--work", default="/content/qmmm_runs")
    ap.add_argument("--cases-file", required=True, help="lista de PDB ids, uno por línea")
    ap.add_argument("--mode", default="gbsa", choices=["gbsa", "pbsa", "both"])
    ap.add_argument("--ligand-mode", default="ph74", choices=["ph74", "crystal"])
    ap.add_argument("--ligand-forcefield", default="smirnoff",
                    choices=["auto", "gaff", "smirnoff"],
                    help="smirnoff = OpenFF 2.1.0/MMFF94 (rápido, sin AM1-BCC/sqm)")
    ap.add_argument("--ligand-charge-model", default="pm7", choices=["pm7", "mm"],
                    help="cargas parciales del ligando en GBSA/PBSA (pm7 = Mulliken PM7)")
    ap.add_argument("--platform", default="auto")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--min-iter", type=int, default=100)
    ap.add_argument("--min-restraint", type=float, default=5000.0)
    ap.add_argument("--pb-spacing", type=float, default=1.5)
    ap.add_argument("--pb-margin", type=float, default=12.0)
    ap.add_argument("--pb-max-iter", type=int, default=1200)
    ap.add_argument("--ionic-strength", type=float, default=0.0)
    ap.add_argument("--ph", type=float, default=7.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    inputs = Path(args.inputs)
    results = Path(args.results)
    work_root = Path(args.work)
    results.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    cases = [line.strip().upper() for line in Path(args.cases_file).read_text().splitlines()
             if line.strip() and not line.strip().startswith("#")]
    manifest = {}
    mpath = inputs / "manifest.csv"
    if mpath.is_file():
        with mpath.open(newline="") as fh:
            for row in csv.DictReader(fh):
                manifest[row.get("pdb", "").strip().upper()] = row
    env_info = qmmm_energy.check_qmmm_environment(platform=args.platform,
                                                   require_gpu=args.require_gpu)
    print("QM/MM environment:", json.dumps({k: env_info.get(k) for k in (
        "ok", "missing", "platforms", "platform_selected", "cuda_available",
        "libmopac", "backend_dir", "antechamber")}, ensure_ascii=False), flush=True)
    if not env_info.get("ok"):
        print("ERROR: entorno QM/MM incompleto: " + ", ".join(env_info.get("missing", [])),
              file=sys.stderr, flush=True)
        return 2
    obabel = _find_obabel()
    if not obabel:
        print("ERROR: no se encontró obabel en el entorno", file=sys.stderr, flush=True)
        return 2
    print(f"casos={len(cases)} mode={args.mode} min_iter={args.min_iter} "
          f"pb_spacing={args.pb_spacing} obabel={obabel}", flush=True)

    run_tag = (f"mode={args.mode};min={args.min_iter};restr={args.min_restraint};"
               f"pb={args.pb_spacing};pbmax={args.pb_max_iter};ions={args.ionic_strength};"
               f"ph={args.ph};lig={args.ligand_mode};ligff={args.ligand_forcefield};"
               f"ligq={args.ligand_charge_model}")
    n_ok = n_skip = n_fail = 0
    for idx, pdb in enumerate(cases, 1):
        out_json = results / f"{pdb}.json"
        if out_json.is_file() and not args.force:
            try:
                old = json.loads(out_json.read_text(encoding="utf-8"))
                same_tag = (old.get("runner_tag") == run_tag
                            or (old.get("runner_tag") is None
                                and old.get("runner_mode") == args.mode
                                and old.get("protocol") == args.mode))
                if old.get("status") == "ok" and same_tag:
                    print(f"[{idx}/{len(cases)}] {pdb}: ya existe -> skip", flush=True)
                    n_skip += 1
                    continue
                if old.get("status") == "ligand_prep_failed" and not args.force:
                    print(f"[{idx}/{len(cases)}] {pdb}: ligand_prep_failed -> skip", flush=True)
                    n_skip += 1
                    continue
            except Exception:
                pass
        t0 = time.time()
        print(f"[{idx}/{len(cases)}] {pdb}: preparando...", flush=True)
        try:
            run_dir = prepare_case_dir(inputs, pdb, work_root, args.ligand_mode, obabel)
            print(f"    [{pdb}] preparado; ejecutando QM/MM-{args.mode.upper()}...", flush=True)

            def prog(msg: str, _pdb=pdb) -> None:
                print(f"    [{_pdb}] {msg}", flush=True)

            res = qmmm_energy.compute_pose_qmmm_energy(
                str(run_dir), pose_rank=1, mode=args.mode,
                platform=args.platform, require_gpu=args.require_gpu,
                ph=args.ph, ligand_forcefield=args.ligand_forcefield,
                ligand_charge_model=args.ligand_charge_model,
                minimize=(args.min_iter > 0),
                minimize_max_iterations=args.min_iter,
                minimize_restraint_k=args.min_restraint,
                ionic_strength_M=args.ionic_strength,
                pb_spacing_A=args.pb_spacing, pb_margin_A=args.pb_margin,
                pb_max_iter=args.pb_max_iter,
                progress=prog if args.verbose else None,
                use_cache=False, save_structures=False)
            res["pdb"] = pdb
            res["status"] = "ok"
            res["runner_mode"] = args.mode
            res["protocol"] = args.mode
            res["runner_tag"] = run_tag
            res["elapsed_s"] = round(time.time() - t0, 2)
            row = manifest.get(pdb, {})
            for k in ("expt_pK", "expt_delta_g_kcal_mol", "heavy_atoms",
                      "charge_ph74", "covalent_like", "edock_robust_score"):
                if k in row and row[k] != "":
                    res.setdefault(k, row[k])
            _write_json_atomic(out_json, res)
            s = res.get("summary", {})
            print(f"  [{idx}/{len(cases)}] {pdb}: ok {res.get('elapsed_s')}s "
                  f"dE_int={s.get('delta_e_interaction_gas_kcal_mol')} "
                  f"dG_GB = {s.get('delta_g_qmmm_gbsa_kcal_mol')} "
                  f"dG_PB = {s.get('delta_g_qmmm_pbsa_kcal_mol')} "
                  f"ff={res.get('ligand_forcefield')}", flush=True)
            n_ok += 1
            gc.collect()
        except LigandPrepError as exc:
            rec = {"pdb": pdb, "status": "ligand_prep_failed",
                   "runner_mode": args.mode, "protocol": args.mode,
                   "runner_tag": run_tag,
                   "error": str(exc), "elapsed_s": round(time.time() - t0, 2)}
            _write_json_atomic(out_json, rec)
            print(f"  [{idx}/{len(cases)}] {pdb}: ligand_prep_failed ({exc})", flush=True)
            n_fail += 1
        except Exception as exc:
            rec = {"pdb": pdb, "status": "error", "runner_mode": args.mode,
                   "protocol": args.mode, "runner_tag": run_tag, "error": str(exc),
                   "traceback": traceback.format_exc()[-2000:],
                   "elapsed_s": round(time.time() - t0, 2)}
            _write_json_atomic(out_json, rec)
            print(f"  [{idx}/{len(cases)}] {pdb}: ERROR {type(exc).__name__}: {exc}",
                  flush=True)
            n_fail += 1
            gc.collect()

    # Summary CSV from all per-case JSONs in results/
    rows = []
    for jf in sorted(results.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        pdb = d.get("pdb") or jf.stem
        row = manifest.get(pdb, {})
        s = d.get("summary") or {}
        comp = d.get("components") or {}
        gb = comp.get("gbsa") or {}
        pb = comp.get("pbsa") or {}
        mininfo = d.get("minimization") or {}
        rows.append({
            "pdb": pdb,
            "status": d.get("status", "ok"),
            "protocol": d.get("protocol", d.get("runner_mode", "")),
            "expt_pK": row.get("expt_pK", ""),
            "expt_dG": row.get("expt_delta_g_kcal_mol", ""),
            "heavy_atoms": row.get("heavy_atoms", ""),
            "charge_ph74": row.get("charge_ph74", ""),
            "old_cpu_raw_dG": row.get("delta_g_cosmo_kcal_mol", ""),
            "ligand_forcefield": d.get("ligand_forcefield", ""),
            "platform": d.get("platform", ""),
            "delta_e_int": s.get("delta_e_interaction_gas_kcal_mol"),
            "delta_g_solv_gbsa": s.get("delta_g_solv_gbsa_kcal_mol"),
            "delta_g_gbsa": s.get("delta_g_qmmm_gbsa_kcal_mol"),
            "delta_g_solv_pbsa": s.get("delta_g_solv_pbsa_kcal_mol"),
            "delta_g_pbsa": s.get("delta_g_qmmm_pbsa_kcal_mol"),
            "gbsa_complex": gb.get("complex_kcal_mol"),
            "gbsa_receptor": gb.get("receptor_kcal_mol"),
            "gbsa_ligand": gb.get("ligand_kcal_mol"),
            "pbsa_complex": (pb.get("complex") or {}).get("total_kcal_mol"),
            "pbsa_receptor": (pb.get("receptor") or {}).get("total_kcal_mol"),
            "pbsa_ligand": (pb.get("ligand") or {}).get("total_kcal_mol"),
            "min_rmsd_A": mininfo.get("ligand_heavy_rmsd_A"),
            "elapsed_s": d.get("elapsed_s"),
            "error": (d.get("error") or "")[:300],
        })
    if rows:
        cols = list(rows[0].keys())
        with (results / "qmmm_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"terminado: ok={n_ok} skip={n_skip} fail={n_fail} total_results={len(rows)}", flush=True)
    print("resumen:", results / "qmmm_summary.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
