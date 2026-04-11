"""Postprocess docked chains, then optionally redock the accepted set with MCTS."""

from __future__ import annotations

import argparse
import importlib
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from .colores import prepare_target_torch, project_atoms_to_grid_soft_torch, read_mrc
except ImportError:  # pragma: no cover - direct script execution fallback
    from colores import prepare_target_torch, project_atoms_to_grid_soft_torch, read_mrc  # type: ignore


@dataclass
class ChainModel:
    key: str
    source_path: str
    source_chain_id: str
    atom_lines: List[str]
    atom_coords_abs: np.ndarray
    atom_residue_index: np.ndarray
    residue_keys: List[str]
    coords_abs_torch: Optional[torch.Tensor] = None
    coords_centered: Optional[torch.Tensor] = None
    filtered_map: Optional[torch.Tensor] = None


def iter_pdb_paths(root: str) -> Iterable[str]:
    path = Path(root)
    if path.is_file():
        if path.suffix.lower() == ".pdb":
            yield str(path.resolve())
        return
    for pdb in sorted(path.rglob("*.pdb")):
        if pdb.is_file():
            yield str(pdb.resolve())


def map_origin_plus_center(em_map) -> np.ndarray:
    dx, dy, dz = (float(v) for v in em_map.voxel)
    try:
        xorg, yorg, zorg = em_map.origin
    except Exception:
        xorg, yorg, zorg = 0.0, 0.0, 0.0
    nz, ny, nx = em_map.data.shape
    center = np.array(
        [(nx - 1) * dx / 2.0, (ny - 1) * dy / 2.0, (nz - 1) * dz / 2.0],
        dtype=np.float32,
    )
    origin = np.array([xorg, yorg, zorg], dtype=np.float32)
    return origin + center


def parse_pdb_chains(path: str) -> List[ChainModel]:
    grouped: Dict[str, Dict[str, object]] = {}
    order: List[str] = []

    with open(path, "r") as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue

            chain_id = line[21].strip() or "_"
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            if chain_id not in grouped:
                grouped[chain_id] = {
                    "atom_lines": [],
                    "coords": [],
                    "atom_residue_index": [],
                    "residue_lookup": {},
                    "residue_keys": [],
                }
                order.append(chain_id)

            entry = grouped[chain_id]
            residue_key = _residue_key(line)
            residue_lookup = entry["residue_lookup"]
            if residue_key not in residue_lookup:
                residue_lookup[residue_key] = len(entry["residue_keys"])
                entry["residue_keys"].append(residue_key)

            atom_lines = entry["atom_lines"]
            coords = entry["coords"]
            atom_residue_index = entry["atom_residue_index"]
            atom_lines.append(line.rstrip("\n"))
            coords.append((x, y, z))
            atom_residue_index.append(residue_lookup[residue_key])

    chains: List[ChainModel] = []
    stem = Path(path).stem
    resolved = str(Path(path).resolve())
    for chain_id in order:
        entry = grouped[chain_id]
        coords = np.asarray(entry["coords"], dtype=np.float32)
        if coords.size == 0:
            continue
        label = chain_id if chain_id != "_" else "blank"
        chains.append(
            ChainModel(
                key=f"{stem}:{label}",
                source_path=resolved,
                source_chain_id=chain_id,
                atom_lines=list(entry["atom_lines"]),
                atom_coords_abs=coords,
                atom_residue_index=np.asarray(entry["atom_residue_index"], dtype=np.int64),
                residue_keys=list(entry["residue_keys"]),
            )
        )
    return chains


@torch.no_grad()
def prepare_chain_tensors(
    chain: ChainModel,
    *,
    shape: Tuple[int, int, int],
    voxel: Tuple[float, float, float],
    origin_center: np.ndarray,
    F_filter: torch.Tensor,
    device: torch.device,
) -> None:
    coords_abs = torch.as_tensor(chain.atom_coords_abs, dtype=torch.float32, device=device)
    origin_center_t = torch.as_tensor(origin_center, dtype=torch.float32, device=device)
    coords_centered = coords_abs - origin_center_t
    occ = project_atoms_to_grid_soft_torch(coords_centered.unsqueeze(0), shape, voxel)[0]
    filtered = torch.fft.ifftn(
        torch.fft.fftn(occ, dim=(0, 1, 2)) * F_filter.to(device),
        dim=(0, 1, 2),
    ).real.to(torch.float32)

    chain.coords_abs_torch = coords_abs
    chain.coords_centered = coords_centered
    chain.filtered_map = filtered


@torch.no_grad()
def complex_correlation(chains: Sequence[ChainModel], A_masked: torch.Tensor) -> float:
    if not chains:
        return 0.0
    filtered_maps = [chain.filtered_map for chain in chains if chain.filtered_map is not None]
    if not filtered_maps:
        return 0.0

    total = torch.stack(filtered_maps, dim=0).sum(dim=0)
    denom = torch.sqrt(torch.sum(total * total)) + 1e-8
    numer = torch.sum(total * A_masked)
    return float((numer / denom).item())


@torch.no_grad()
def resolve_reference_clashes(
    chains: Sequence[ChainModel],
    A_masked: torch.Tensor,
    *,
    clash_distance: float,
    max_clash_fraction: float,
    chunk_size: int,
) -> Tuple[List[ChainModel], float]:
    selected = list(chains)
    current_score = complex_correlation(selected, A_masked)

    while True:
        pair = _worst_conflict_pair(
            selected,
            clash_distance=clash_distance,
            max_clash_fraction=max_clash_fraction,
            chunk_size=chunk_size,
        )
        if pair is None:
            return selected, current_score

        i, j = pair
        without_i = [chain for k, chain in enumerate(selected) if k != i]
        without_j = [chain for k, chain in enumerate(selected) if k != j]
        score_i = complex_correlation(without_i, A_masked)
        score_j = complex_correlation(without_j, A_masked)

        if score_i >= score_j:
            selected = without_i
            current_score = score_i
        else:
            selected = without_j
            current_score = score_j


@torch.no_grad()
def maybe_add_candidate(
    selected: Sequence[ChainModel],
    candidate: ChainModel,
    A_masked: torch.Tensor,
    *,
    current_score: float,
    clash_distance: float,
    max_clash_fraction: float,
    improve_eps: float,
    chunk_size: int,
) -> Tuple[bool, List[ChainModel], float, List[str], List[str]]:
    survivors: List[ChainModel] = []
    removed_keys: List[str] = []
    soft_ok: List[str] = []

    for chain in selected:
        frac_chain, frac_candidate = clash_fraction(
            chain,
            candidate,
            clash_distance=clash_distance,
            chunk_size=chunk_size,
        )
        if frac_chain <= max_clash_fraction and frac_candidate <= max_clash_fraction:
            survivors.append(chain)
            if frac_chain > 0.0 or frac_candidate > 0.0:
                soft_ok.append(chain.key)
        else:
            removed_keys.append(chain.key)

    proposal = survivors + [candidate]
    next_score = complex_correlation(proposal, A_masked)
    if next_score > (float(current_score) + float(improve_eps)):
        return True, proposal, next_score, removed_keys, soft_ok
    return False, list(selected), float(current_score), [], []


@torch.no_grad()
def clash_fraction(
    left: ChainModel,
    right: ChainModel,
    *,
    clash_distance: float,
    chunk_size: int,
) -> Tuple[float, float]:
    if left.coords_abs_torch is None or right.coords_abs_torch is None:
        raise RuntimeError("Chain tensors must be prepared before clash checks.")

    thresh2 = float(clash_distance) * float(clash_distance)
    left_coords = left.coords_abs_torch
    right_coords = right.coords_abs_torch

    left_hit = torch.zeros(left.atom_coords_abs.shape[0], dtype=torch.bool, device=left_coords.device)
    right_hit = torch.zeros(right.atom_coords_abs.shape[0], dtype=torch.bool, device=right_coords.device)

    n_left = left_coords.shape[0]
    n_right = right_coords.shape[0]
    for i in range(0, n_left, chunk_size):
        left_chunk = left_coords[i:i + chunk_size]
        for j in range(0, n_right, chunk_size):
            right_chunk = right_coords[j:j + chunk_size]
            diff = left_chunk[:, None, :] - right_chunk[None, :, :]
            dist2 = torch.sum(diff * diff, dim=-1)
            hit = dist2 <= thresh2
            if torch.any(hit):
                left_hit[i:i + left_chunk.shape[0]] |= torch.any(hit, dim=1)
                right_hit[j:j + right_chunk.shape[0]] |= torch.any(hit, dim=0)

    left_frac = _residue_fraction(left, left_hit)
    right_frac = _residue_fraction(right, right_hit)
    return left_frac, right_frac


def _worst_conflict_pair(
    chains: Sequence[ChainModel],
    *,
    clash_distance: float,
    max_clash_fraction: float,
    chunk_size: int,
) -> Optional[Tuple[int, int]]:
    best_pair: Optional[Tuple[int, int]] = None
    best_score = -1.0
    for i in range(len(chains)):
        for j in range(i + 1, len(chains)):
            frac_i, frac_j = clash_fraction(
                chains[i],
                chains[j],
                clash_distance=clash_distance,
                chunk_size=chunk_size,
            )
            if frac_i <= max_clash_fraction and frac_j <= max_clash_fraction:
                continue
            severity = max(frac_i, frac_j)
            if severity > best_score:
                best_score = severity
                best_pair = (i, j)
    return best_pair


def _residue_fraction(chain: ChainModel, atom_hit: torch.Tensor) -> float:
    if not chain.residue_keys:
        return 0.0
    atom_hit_np = atom_hit.detach().cpu().numpy()
    if not np.any(atom_hit_np):
        return 0.0
    residue_hit = np.zeros(len(chain.residue_keys), dtype=bool)
    residue_hit[chain.atom_residue_index[atom_hit_np]] = True
    return float(residue_hit.sum() / max(len(chain.residue_keys), 1))


def _residue_key(line: str) -> str:
    res_name = line[17:20].strip()
    res_seq = line[22:26].strip()
    insertion = line[26].strip()
    return f"{res_name}:{res_seq}:{insertion or '_'}"


def import_mcts_module():
    if __package__:
        return importlib.import_module(".mcts_dock", package=__package__)

    pkg_dir = Path(__file__).resolve().parent
    parent = pkg_dir.parent
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    return importlib.import_module(f"{pkg_dir.name}.mcts_dock")


MCTS = import_mcts_module()


def safe_name(text: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))
    out = out.strip("._")
    return out or "chain"


def choose_device(device_arg: str) -> torch.device:
    use_cuda = torch.cuda.is_available() and ("cuda" in str(device_arg).lower())
    return torch.device(device_arg if use_cuda else "cpu")


def write_single_chain_pdb(chain: ChainModel, out_path: str) -> None:
    atom_serial = 1
    with open(out_path, "w") as out:
        out.write("REMARK Joint PDB written by arnesearch.postprocessing\n")
        out.write("REMARK Exported single-chain database entry\n")
        out.write("REMARK Components: 1\n")
        out.write(f"REMARK Component 1: {chain.key}\n")
        out.write(f"REMARK   source={chain.source_path}\n")
        out.write(f"REMARK   orig_chain={chain.source_chain_id}\n")
        for line in chain.atom_lines:
            line80 = line.rstrip("\n").ljust(80)
            new_line = (
                f"{line80[0:6]}"
                f"{atom_serial:5d}"
                f"{line80[11:21]}"
                f"A"
                f"{line80[22:80]}"
            )
            out.write(new_line.rstrip() + "\n")
            atom_serial += 1
        out.write("TER\n")
        out.write("END\n")


def write_postprocessed_joint_pdb(chains: List[ChainModel], out_path: str, final_corr: float) -> None:
    chain_ids = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    if len(chains) > len(chain_ids):
        raise ValueError("Too many chains for available chain IDs in this simple writer.")

    atom_serial = 1
    with open(out_path, "w") as out:
        out.write("REMARK Joint PDB written by arnesearch.postprocessing\n")
        out.write("REMARK Stage: postprocessed accepted-chain set before redocking MCTS\n")
        out.write(f"REMARK Final corr_total: {final_corr:.6f}\n")
        out.write(f"REMARK Components: {len(chains)}\n")
        for i, chain in enumerate(chains, start=1):
            new_chain_id = chain_ids[i - 1]
            out.write(f"REMARK Component {i}: {chain.key}\n")
            out.write(f"REMARK   source={chain.source_path}\n")
            out.write(f"REMARK   orig_chain={chain.source_chain_id}\n")
            for line in chain.atom_lines:
                line80 = line.rstrip("\n").ljust(80)
                new_line = (
                    f"{line80[0:6]}"
                    f"{atom_serial:5d}"
                    f"{line80[11:21]}"
                    f"{new_chain_id}"
                    f"{line80[22:80]}"
                )
                out.write(new_line.rstrip() + "\n")
                atom_serial += 1
            out.write("TER\n")
        out.write("END\n")


def export_chain_database(chains: List[ChainModel], out_dir: str) -> Dict[str, str]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    name_to_path: Dict[str, str] = {}
    for i, chain in enumerate(chains, start=1):
        base = safe_name(chain.key)
        name = f"{i:02d}_{base}"
        path = out_root / f"{name}.pdb"
        j = 2
        while name in name_to_path or path.exists():
            name = f"{i:02d}_{base}__{j}"
            path = out_root / f"{name}.pdb"
            j += 1
        write_single_chain_pdb(chain, str(path))
        name_to_path[name] = str(path.resolve())
    return name_to_path


@torch.no_grad()
def run_postprocessing(args: argparse.Namespace, dev: torch.device):
    em_map = read_mrc(args.mrc)
    _FA, F_filter, mask, A_normed = prepare_target_torch(
        em_map, float(args.res), float(args.cutoff), int(args.corr_mode), dev
    )
    A_masked = (A_normed * mask).to(torch.float32)
    shape = tuple(int(x) for x in em_map.data.shape)
    voxel = tuple(float(x) for x in em_map.voxel)
    origin_center = map_origin_plus_center(em_map)

    reference_chains = parse_pdb_chains(args.reference_pdb)
    if not reference_chains:
        raise RuntimeError("Reference PDB contains no chains with ATOM/HETATM records.")

    for ch in reference_chains:
        prepare_chain_tensors(
            ch,
            shape=shape,
            voxel=voxel,
            origin_center=origin_center,
            F_filter=F_filter,
            device=dev,
        )

    ref_score = complex_correlation(reference_chains, A_masked)
    print(f"[reference] starting chains={len(reference_chains)}  corr={ref_score:.6f}")
    selected, current_score = resolve_reference_clashes(
        reference_chains,
        A_masked,
        clash_distance=float(args.clash_distance),
        max_clash_fraction=float(args.max_clash_fraction),
        chunk_size=int(args.chunk_size),
    )
    print(f"[reference] after clash cleanup: chains={len(selected)}  corr={current_score:.6f}")

    ref_abs = os.path.abspath(args.reference_pdb)
    for pdb_path in iter_pdb_paths(args.pdb_folder):
        if os.path.abspath(pdb_path) == ref_abs:
            continue
        candidate_chains = parse_pdb_chains(pdb_path)
        if not candidate_chains:
            continue
        print(f"[scan] {Path(pdb_path).name}: {len(candidate_chains)} chains")
        for candidate in candidate_chains:
            prepare_chain_tensors(
                candidate,
                shape=shape,
                voxel=voxel,
                origin_center=origin_center,
                F_filter=F_filter,
                device=dev,
            )
            accepted, next_selected, next_score, removed_keys, soft_ok = maybe_add_candidate(
                selected,
                candidate,
                A_masked,
                current_score=current_score,
                clash_distance=float(args.clash_distance),
                max_clash_fraction=float(args.max_clash_fraction),
                improve_eps=float(args.improve_eps),
                chunk_size=int(args.chunk_size),
            )
            if accepted:
                removed_txt = ", ".join(removed_keys) if removed_keys else "none"
                soft_txt = ", ".join(soft_ok) if soft_ok else "none"
                print(
                    f"[accept] {candidate.key}  corr {current_score:.6f} -> {next_score:.6f}  "
                    f"removed={removed_txt}  allowed_soft_clashes={soft_txt}"
                )
                selected = next_selected
                current_score = next_score

    return em_map, selected, current_score


@torch.no_grad()
def run_redocking_mcts(
    args: argparse.Namespace,
    em_map,
    name_to_path: Dict[str, str],
    dev: torch.device,
):
    if not name_to_path:
        raise RuntimeError("Accepted chain database is empty; cannot run docking MCTS.")

    n_components = (
        int(args.mcts_n_components)
        if args.mcts_n_components is not None
        else len(name_to_path)
    )
    if n_components <= 0:
        raise ValueError("mcts_n_components must be positive.")
    if (not bool(args.mcts_allow_reuse)) and n_components > len(name_to_path):
        raise ValueError(
            "mcts_n_components exceeds the number of accepted chains, but --mcts-allow-reuse is off."
        )

    db = MCTS.ProteinDB(name_to_path, dev)

    steric_weight = float(args.steric_weight)
    steric_thresh = float(args.steric_thresh)
    steric_power = float(args.steric_power)
    if bool(args.steric_off):
        steric_weight = 0.0
    steric_hard = (
        bool(args.clash_hard)
        and (not bool(args.steric_off))
        and (not bool(args.steric_soft_only))
    )

    engine = MCTS.DockingEngine(
        em_map,
        db,
        res=float(args.res),
        cutoff=float(args.cutoff),
        corr_mode=int(args.corr_mode),
        deg_fine=float(args.deg_fine),
        deg_coarse=(None if args.deg_coarse is None else float(args.deg_coarse)),
        top_k=int(args.top_k),
        batch_size=int(args.batch_size),
        clash_hard=bool(args.clash_hard),
        clash_thresh=float(args.clash_thresh),
        clash_weight=float(args.clash_weight),
        clash_power=float(args.clash_power),
        steric_hard=steric_hard,
        steric_radius=float(args.steric_radius),
        steric_eps=float(args.steric_eps),
        steric_weight=steric_weight,
        steric_thresh=steric_thresh,
        steric_power=steric_power,
        p0_cache_size=16,
        dock_cache_size=4096,
    )

    rng = random.Random(int(args.mcts_seed))
    policy = MCTS.ProposalPolicy(
        all_names=db.names(),
        graph=None,
        similarity_index=None,
        rng=rng,
        init_k=int(args.mcts_init_k),
        replace_k=int(args.mcts_replace_k),
        similarity_mode="off",
    )

    print(
        f"[mcts] chain_db={len(name_to_path)}  n_components={n_components}  "
        f"iters={int(args.mcts_iters)}  c_uct={float(args.mcts_c_uct):.3f}"
    )
    result = MCTS.run_mcts(
        engine,
        policy,
        n_components=n_components,
        iters=int(args.mcts_iters),
        c_uct=float(args.mcts_c_uct),
        allow_reuse=bool(args.mcts_allow_reuse),
        rollout_deg=(None if args.mcts_rollout_deg is None else float(args.mcts_rollout_deg)),
        rollout_k=int(args.mcts_rollout_k),
        keep_top=int(args.mcts_keep_top),
        progress=(not bool(args.no_progress)),
    )
    best_state = result.get("best_state")
    if best_state is None:
        raise RuntimeError("Docking MCTS did not produce a terminal state.")
    return db, result, best_state


def default_postprocessed_path(output_pdb: str) -> str:
    p = Path(output_pdb)
    stem = p.stem if p.suffix else p.name
    parent = p.parent if p.parent != Path("") else Path(".")
    return str((parent / f"{stem}_postprocessed_input.pdb").resolve())


def default_chain_db_dir(output_pdb: str) -> str:
    p = Path(output_pdb)
    stem = p.stem if p.suffix else p.name
    parent = p.parent if p.parent != Path("") else Path(".")
    return str((parent / f"{stem}_chain_db").resolve())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser("Postprocess chains, then redock the accepted set with MCTS")
    ap.add_argument("mrc", help="Input MRC map")
    ap.add_argument("reference_pdb", help="Reference PDB whose chains are the starting set")
    ap.add_argument("pdb_folder", help="Folder of candidate PDB files to scan chain-by-chain")
    ap.add_argument("output_pdb", help="Final output PDB after the docking MCTS")

    ap.add_argument("-res", "--res", type=float, default=12.0, help="Filtering resolution in Angstrom")
    ap.add_argument("-cutoff", "--cutoff", type=float, default=0.04, help="Map threshold / cutoff")
    ap.add_argument("--corr-mode", type=int, choices=[0, 1], default=1, help="0=Gaussian, 1=LoG")
    ap.add_argument("--device", type=str, default="cuda:0", help="Torch device")

    ap.add_argument("--clash-distance", type=float, default=2.0, help="Atom-atom clash distance in Angstrom")
    ap.add_argument(
        "--max-clash-fraction",
        type=float,
        default=0.0,
        help="Allowed clashing-residue fraction before a pair is treated as a true conflict.",
    )
    ap.add_argument(
        "--improve-eps",
        type=float,
        default=1e-6,
        help="Minimum correlation improvement to accept a candidate chain",
    )
    ap.add_argument("--chunk-size", type=int, default=256, help="Chunk size for clash distance checks")

    ap.add_argument("--postprocessed-pdb", type=str, default=None, help="Optional path for the intermediate accepted-chain PDB")
    ap.add_argument("--chain-db-dir", type=str, default=None, help="Directory to store accepted chains as a per-chain docking database")

    ap.add_argument("--deg-fine", type=float, default=20.0, help="Fine angular step for the redocking MCTS")
    ap.add_argument("--deg-coarse", type=float, default=None, help="Optional coarse angular step for the redocking MCTS")
    ap.add_argument("--top-k", type=int, default=100, help="Top coarse orientations kept during two-stage docking")
    ap.add_argument("--batch-size", type=int, default=128, help="Angular batch size for docking")

    ap.add_argument("--clash-hard", action="store_true", help="Hard-forbid strong overlap during redocking MCTS")
    ap.add_argument("--clash-thresh", type=float, default=0.85, help="Normalized overlap threshold for hard/soft clash control")
    ap.add_argument("--clash-weight", type=float, default=0.0, help="Soft overlap penalty weight")
    ap.add_argument("--clash-power", type=float, default=2.0, help="Power used by the soft overlap penalty")

    ap.add_argument("--steric-radius", type=float, default=2.0, help="Excluded-volume radius in Angstrom")
    ap.add_argument("--steric-eps", type=float, default=1e-3, help="Forbidden-overlap threshold for hard steric masking")
    ap.add_argument("--steric-weight", type=float, default=0.0, help="Soft steric penalty weight")
    ap.add_argument("--steric-thresh", type=float, default=0.0, help="Allowed normalized steric overlap before soft penalty activates")
    ap.add_argument("--steric-power", type=float, default=1.0, help="Exponent for the soft steric penalty")
    ap.add_argument("--steric-soft-only", action="store_true", help="Disable hard steric masking while keeping soft steric penalty")
    ap.add_argument("--steric-off", action="store_true", help="Disable steric masking and soft steric penalty")

    ap.add_argument(
        "--mcts-n-components",
        type=int,
        default=None,
        help="How many components the final redocking MCTS should place; defaults to all accepted chains",
    )
    ap.add_argument("--mcts-iters", type=int, default=300, help="Number of simulations for the redocking MCTS")
    ap.add_argument("--mcts-c-uct", type=float, default=1.5, help="UCT exploration constant for the redocking MCTS")
    ap.add_argument("--mcts-init-k", type=int, default=16, help="How many proposals to consider for a new slot")
    ap.add_argument("--mcts-replace-k", type=int, default=16, help="How many replacement proposals to consider")
    ap.add_argument("--mcts-rollout-k", type=int, default=4, help="Best-of-k candidate evaluation during rollout")
    ap.add_argument("--mcts-rollout-deg", type=float, default=None, help="Optional coarser angular step used only during rollouts")
    ap.add_argument("--mcts-keep-top", type=int, default=30, help="How many top terminal MCTS states to retain")
    ap.add_argument("--mcts-seed", type=int, default=0, help="Random seed for the redocking MCTS")
    ap.add_argument("--mcts-allow-reuse", action="store_true", help="Allow the redocking MCTS to reuse an accepted chain")
    ap.add_argument("--mcts-top-pdb-dir", type=str, default=None, help="Optional directory for writing top retained MCTS PDBs")

    ap.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars in the redocking MCTS")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    dev = choose_device(args.device)
    torch.set_grad_enabled(False)

    postprocessed_pdb = args.postprocessed_pdb or default_postprocessed_path(args.output_pdb)
    chain_db_dir = args.chain_db_dir or default_chain_db_dir(args.output_pdb)

    print(f"Map: {args.mrc}")
    print(f"Reference: {args.reference_pdb}")
    print(f"Folder: {args.pdb_folder}")
    print(f"Postprocessed PDB: {postprocessed_pdb}")
    print(f"Chain DB dir: {chain_db_dir}")
    print(f"Final MCTS PDB: {args.output_pdb}")
    print(
        f"device={dev}  res={float(args.res):.3f}  cutoff={float(args.cutoff):.3f}  "
        f"clash_distance={float(args.clash_distance):.3f}  "
        f"max_clash_fraction={float(args.max_clash_fraction):.3f}"
    )

    em_map, selected, current_score = run_postprocessing(args, dev)
    write_postprocessed_joint_pdb(selected, postprocessed_pdb, current_score)
    print(f"[post] wrote accepted-chain PDB to: {os.path.abspath(postprocessed_pdb)}")

    name_to_path = export_chain_database(selected, chain_db_dir)
    print(f"[post] exported {len(name_to_path)} accepted chains to chain DB: {os.path.abspath(chain_db_dir)}")

    db, result, best_state = run_redocking_mcts(args, em_map, name_to_path, dev)
    MCTS.print_solution(best_state)
    MCTS.write_joint_pdb(best_state, db, em_map, args.output_pdb)

    top_states = result.get("top_states") or []
    if args.mcts_top_pdb_dir:
        out_dir = Path(args.mcts_top_pdb_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, st in enumerate(top_states, start=1):
            MCTS.write_joint_pdb(st, db, em_map, str(out_dir), tag=f"mcts_{i:02d}")
        print(f"[mcts] wrote {len(top_states)} top-state PDBs to: {out_dir.resolve()}")

    print(f"[done] postprocessed corr={current_score:.6f}")
    print(f"[done] best redocking MCTS corr={best_state.corr_frozen:.6f}")
    print(f"[done] final MCTS PDB: {os.path.abspath(args.output_pdb)}")


if __name__ == "__main__":
    main()
