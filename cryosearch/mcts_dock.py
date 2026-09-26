#!/usr/bin/env python3
"""MCTS multimer docking (freeze/replace) using PyTorch docking primitives."""

import argparse
import importlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Any, Set
import hashlib
import itertools
import numpy as np
import torch
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    from .colores import (
        read_mrc,
        read_pdb_coords,
        prepare_target_torch,
        euler_grid,
        euler_zyz_matrix_torch,
        project_atoms_to_grid_soft_torch,
        wrap_voxel_shift,
        BestFit,
    )
    from .foldseek_graph import (
        FoldseekClusterGraph,
        load_foldseek_cluster_graph,
        load_foldseek_search_graph,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from colores import (  # type: ignore
        read_mrc,
        read_pdb_coords,
        prepare_target_torch,
        euler_grid,
        euler_zyz_matrix_torch,
        project_atoms_to_grid_soft_torch,
        wrap_voxel_shift,
        BestFit,
    )
    from foldseek_graph import (  # type: ignore
        FoldseekClusterGraph,
        load_foldseek_cluster_graph,
        load_foldseek_search_graph,
    )


def _file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_graph_bias(
    graph_strength: Optional[float],
    graph_eps: Optional[float],
) -> Tuple[float, float]:
    """Return ``(strength, uniform_probability)`` for graph proposals."""
    if graph_strength is not None and graph_eps is not None:
        raise ValueError("--graph-strength and --graph-eps are mutually exclusive")
    if graph_strength is not None:
        strength = float(graph_strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError("--graph-strength must be between 0 and 1")
        return strength, 1.0 - strength

    uniform_probability = 0.05 if graph_eps is None else float(graph_eps)
    if not 0.0 <= uniform_probability <= 1.0:
        raise ValueError("--graph-eps must be between 0 and 1")
    return 1.0 - uniform_probability, uniform_probability

def build_monomer_cache_fingerprint(
    mrc_path: str,
    em_map,
    db: "ProteinDB",
    res: float,
    cutoff: float,
    corr_mode: int,
    deg_screen: Optional[float],
    cache_version: int = 1,
) -> Tuple[str, dict]:
    """
    Build a dictionary capturing all relevant info that affects monomer scores,
    and return its SHA256 hash plus the dict itself.
    """
    info: dict = {}
    info["cache_version"] = int(cache_version)

    # Map / MRC info
    mrc_abspath = os.path.abspath(mrc_path)
    info["mrc_path"] = mrc_abspath
    info["mrc_size"] = os.path.getsize(mrc_abspath)
    info["mrc_mtime"] = os.path.getmtime(mrc_abspath)
    info["mrc_sha256"] = _file_sha256(mrc_abspath)

    info["map_shape"] = tuple(int(x) for x in em_map.data.shape)
    info["voxel"] = tuple(float(x) for x in em_map.voxel)

    # Docking params that affect scores
    info["res"] = float(res)
    info["cutoff"] = float(cutoff)
    info["corr_mode"] = int(corr_mode)
    info["deg_screen"] = None if deg_screen is None else float(deg_screen)

    # Database composition + file metadata
    db_meta = []
    for name in sorted(db.names()):
        path = db.name_to_path[name]
        path_abs = os.path.abspath(path)
        db_meta.append({
            "name": name,
            "path": path_abs,
            "size": os.path.getsize(path_abs),
            "mtime": os.path.getmtime(path_abs),
        })
    info["db"] = db_meta

    blob = json.dumps(info, sort_keys=True).encode("utf-8")
    h = hashlib.sha256(blob).hexdigest()
    return h, info



@torch.no_grad()
def build_sphere_kernel_fft(
    shape: Tuple[int, int, int],
    voxel: Tuple[float, float, float],
    radius_ang: float,
    device: torch.device,
) -> torch.Tensor:
    """FFT of a spherical top-hat kernel for circular convolution.

    The kernel is centered at *zero lag* (index 0,0,0) using wrapped indices, so
    convolution via FFT matches the same periodic boundary conditions as the docking
    FFTs.

    Parameters
    ----------
    shape : (nz, ny, nx)
    voxel : (dx, dy, dz) in Å
    radius_ang : radius in Å

    Returns
    -------
    F_kernel : complex64 tensor (nz,ny,nx)
    """
    nz, ny, nx = (int(shape[0]), int(shape[1]), int(shape[2]))
    dx, dy, dz = float(voxel[0]), float(voxel[1]), float(voxel[2])
    r2 = float(radius_ang) * float(radius_ang)

    z = torch.arange(nz, device=device, dtype=torch.int64)
    y = torch.arange(ny, device=device, dtype=torch.int64)
    x = torch.arange(nx, device=device, dtype=torch.int64)

    # Wrap indices into signed displacements for circular convolution.
    z = torch.where(z <= nz // 2, z, z - nz).to(torch.float32) * dz
    y = torch.where(y <= ny // 2, y, y - ny).to(torch.float32) * dy
    x = torch.where(x <= nx // 2, x, x - nx).to(torch.float32) * dx

    Z, Y, X = torch.meshgrid(z, y, x, indexing="ij")
    dist2 = X * X + Y * Y + Z * Z
    kernel = (dist2 <= r2).to(torch.float32)

    return torch.fft.fftn(kernel, dim=(0, 1, 2)).to(torch.complex64)


@dataclass(frozen=True)
class FrozenPlacement:
    name: str
    fit: BestFit
    roll_sign: int  # +1 means roll by (+shift_vox); -1 means roll by (-shift_vox)


@dataclass(frozen=True)
class CurrentPlacement:
    name: str
    fit: BestFit  # fit.corr is predicted corr_total if frozen next


@dataclass(frozen=True)
class State:
    frozen: Tuple[FrozenPlacement, ...]
    corr_frozen: float
    current: Optional[CurrentPlacement]


@torch.no_grad()
def screen_monomers_with_cache(
    engine: "DockingEngine",
    em_map,
    db: "ProteinDB",
    mrc_path: str,
    res: float,
    cutoff: float,
    corr_mode: int,
    deg_screen: Optional[float],
    cache_path: str,
    *,
    progress: bool = True,
) -> List[Tuple[float, str, Optional["BestFit"]]]:
    """
    Monomer screen with on-disk caching.

    If cache_path exists and its fingerprint matches the current configuration,
    we load monomer scores from disk. Otherwise we recompute and overwrite.
    """
    db_names = db.names()

    # Build current fingerprint
    cache_hash, cache_info = build_monomer_cache_fingerprint(
        mrc_path=mrc_path,
        em_map=em_map,
        db=db,
        res=res,
        cutoff=cutoff,
        corr_mode=corr_mode,
        deg_screen=deg_screen,
    )

    # Try loading existing cache
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                data = json.load(f)
            if data.get("hash") == cache_hash:
                cached_entries = data.get("results", [])
                # Guard against truncated caches (e.g., older files that only stored top-K).
                expected_count = len(db_names)
                if len(cached_entries) != expected_count:
                    print(f"[Stage 0] Monomer cache '{cache_path}' incomplete "
                          f"({len(cached_entries)} of {expected_count}); recomputing.")
                    raise ValueError("incomplete cache")

                cached_names = {rec.get("name") for rec in cached_entries}
                if cached_names != set(db_names):
                    print(f"[Stage 0] Monomer cache '{cache_path}' missing proteins; recomputing.")
                    raise ValueError("cache missing names")

                # Reconstruct results list (corr, name, fit=None)
                results: List[Tuple[float, str, Optional["BestFit"]]] = []
                for rec in cached_entries:
                    corr = float(rec["corr"])
                    name = rec["name"]
                    results.append((corr, name, None))
                # Sort descending just in case
                results.sort(key=lambda x: x[0], reverse=True)
                print(f"[Stage 0] Loaded monomer screen from cache '{cache_path}' "
                      f"({len(results)} proteins).")
                print(f"[Stage 0] Cache file: {os.path.abspath(cache_path)}")
                return results
            else:
                print(f"[Stage 0] Monomer cache '{cache_path}' is out of date; recomputing.")
        except Exception as e:
            print(f"[Stage 0] Failed to read monomer cache '{cache_path}' ({e}); recomputing.")

    # Cache missing or invalid: compute from scratch
    names = db.names()
    print(f"[Stage 0] Computing monomer screen for {len(names)} proteins...")
    results_raw = screen_monomers(
        engine,
        names,
        deg_override=deg_screen,
        progress=progress,
    )
    # results_raw: List[(corr, name, fit)]
    # For caching we only store corr & name; fit is not needed here.
    results: List[Tuple[float, str, Optional["BestFit"]]] = [
        (corr, name, fit) for (corr, name, fit) in results_raw
    ]

    # Write cache
    try:
        out = {
            "hash": cache_hash,
            "info": cache_info,
            "results": [
                {"name": name, "corr": corr}
                for (corr, name, _fit) in results
            ],
        }
        with open(cache_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[Stage 0] Saved monomer screen cache to '{cache_path}'.")
    except Exception as e:
        print(f"[Stage 0] Warning: failed to write monomer cache '{cache_path}' ({e}).")

    return results


@torch.no_grad()
def screen_monomers(
    engine: "DockingEngine",
    names: List[str],
    *,
    deg_override: Optional[float] = None,
    progress: bool = True,
) -> List[Tuple[float, str, "BestFit"]]:
    """
    Exhaustively dock each protein in `names` as a monomer against the map.

    Returns a list of (corr, name, fit) for each protein.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    results: List[Tuple[float, str, "BestFit"]] = []

    it = range(len(names))
    if progress and tqdm is not None:
        it = tqdm(it, total=len(names), desc="Monomer screen", dynamic_ncols=True)

    for i in it:
        name = names[i]
        # monomer: no frozen components
        fit = engine.dock_candidate((), name, deg_fine_override=deg_override)
        results.append((float(fit.corr), name, fit))

        if tqdm is None and progress:
            # simple text progress if tqdm isn't present
            print(f"\r[Monomer] {i+1}/{len(names)}: {name}, corr={fit.corr:.4f}", end="", flush=True)

    if tqdm is None and progress:
        print()

    # Sort descending by correlation
    results.sort(key=lambda x: x[0], reverse=True)
    return results


Action = Tuple[str, Optional[str]]  # ("replace", name) or ("freeze", None)


# ----------------------------- LRU cache -----------------------------

def resolve_db_name(query: str, db_names: List[str]) -> str:
    """
    Resolve a user-provided token to a DB name.
    Allows passing 'Q8CDR2' to match 'AF-Q8CDR2-F1-model_v4' if unique.
    """
    q = query.strip()
    if q in db_names:
        return q

    q_low = q.lower()
    hits = [n for n in db_names if q_low in n.lower()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 0:
        raise ValueError(f"Could not resolve protein '{query}' in DB (no substring matches).")
    raise ValueError(
        f"Ambiguous protein token '{query}'. Matches {len(hits)} entries:\n  " +
        "\n  ".join(hits[:30]) + ("\n  ..." if len(hits) > 30 else "")
    )


def parse_manual_list(s: str) -> List[str]:
    # supports comma or whitespace separated
    s = s.strip()
    if not s:
        return []
    if "," in s:
        return [x.strip() for x in s.split(",") if x.strip()]
    return [x.strip() for x in s.split() if x.strip()]



def filter_graph_for_names(
    graph: Optional[Any],
    allowed_names: List[str],
) -> Optional[Any]:
    if graph is None:
        return None
    if isinstance(graph, FoldseekClusterGraph):
        return graph.filtered(allowed_names)
    allowed = set(allowed_names)
    out: Dict[str, List[Tuple[float, str]]] = {}
    for k, vs in graph.items():
        if k not in allowed:
            continue
        vs2 = [(tm, nb) for (tm, nb) in vs if nb in allowed]
        if vs2:
            out[k] = vs2
    return out


class EmbeddingSimilarityIndex:
    """
    Pairwise similarity index backed by APT embeddings and a vector DB.
    """

    def __init__(
        self,
        names: List[str],
        embeddings: torch.Tensor,
        simple_vector_db_cls,
        metric: str = "cosine",
    ):
        if len(names) == 0:
            raise ValueError("Cannot build similarity index with zero proteins.")
        emb = embeddings.detach().to(dtype=torch.float32, device="cpu")
        if emb.ndim != 2:
            raise ValueError(f"Expected embedding matrix (N,D), got {tuple(emb.shape)}")
        if emb.shape[0] != len(names):
            raise ValueError(
                f"Embedding row count ({emb.shape[0]}) does not match name count ({len(names)})."
            )

        self.names = list(names)
        self.name_to_index = {n: i for i, n in enumerate(self.names)}
        self.metric = str(metric)
        self.embeddings = emb

        self.db = simple_vector_db_cls(metric=self.metric)
        self.db.add(self.embeddings, ids=self.names)

        self.score_matrix = self._build_score_matrix()

    def _build_score_matrix(self) -> torch.Tensor:
        n = len(self.names)
        out = torch.full((n, n), float("nan"), dtype=torch.float32)
        for i, _name in enumerate(self.names):
            hits = self.db.search(self.embeddings[i], k=n)[0]
            for h in hits:
                j = self.name_to_index.get(h.id)
                if j is not None:
                    out[i, j] = float(h.score)
        return out

    def score(self, source_name: str, target_name: str) -> Optional[float]:
        i = self.name_to_index.get(source_name)
        j = self.name_to_index.get(target_name)
        if i is None or j is None:
            return None
        v = float(self.score_matrix[i, j].item())
        if not math.isfinite(v):
            return None
        return v

    def aggregate_score(
        self,
        anchors: List[str],
        candidate: str,
        reduce: str = "mean",
    ) -> Optional[float]:
        vals: List[float] = []
        for a in anchors:
            s = self.score(a, candidate)
            if s is None:
                continue
            vals.append(float(s))
        if not vals:
            return None
        if reduce == "max":
            return max(vals)
        if reduce == "min":
            return min(vals)
        return float(sum(vals) / len(vals))


def _import_apt_components(apt_repo_path: Optional[str]):
    """
    Load APT tokenizer + vector DB classes.

    We try the currently installed package first, then retry with `apt_repo_path`
    prepended to sys.path (repo root containing `apt/`).
    """
    errors: List[str] = []
    attempted_paths: List[Optional[str]] = [None]
    if apt_repo_path:
        attempted_paths.append(os.path.abspath(apt_repo_path))

    for pth in attempted_paths:
        try:
            if pth and pth not in sys.path:
                sys.path.insert(0, pth)
            if pth:
                # Handle system python's `apt` package name collision.
                for mod_name in list(sys.modules.keys()):
                    if mod_name == "apt" or mod_name.startswith("apt."):
                        sys.modules.pop(mod_name, None)
            apt_models = importlib.import_module("apt.models")
            apt_vector_db = importlib.import_module("apt.vector_db")
            APTTokenizer = getattr(apt_models, "APTTokenizer")
            SimpleVectorDB = getattr(apt_vector_db, "SimpleVectorDB")
            return APTTokenizer, SimpleVectorDB
        except Exception as e:
            where = "installed apt" if pth is None else f"apt repo path '{pth}'"
            errors.append(f"{where}: {type(e).__name__}: {e}")

    raise RuntimeError(
        "Failed to import APT embedding components. "
        "Install the embeddings branch (`pip install /path/to/apt`) or pass a valid "
        "--similarity-apt-path.\n"
        + "\n".join(errors)
    )


@torch.no_grad()
def build_embedding_similarity_index(
    db: "ProteinDB",
    names: List[str],
    *,
    apt_repo_path: Optional[str],
    tokenizer_ckpt: Optional[str],
    embedding_device: str,
    ntoks: int,
    max_points: int,
    metric: str,
    progress: bool = True,
) -> Tuple[EmbeddingSimilarityIndex, List[str]]:
    """
    Build APT embeddings for proteins and return a vector-db-backed similarity index.
    """
    if ntoks <= 0:
        raise ValueError(f"similarity ntoks must be > 0 (got {ntoks})")
    if max_points <= 0:
        raise ValueError(f"similarity max_points must be > 0 (got {max_points})")

    APTTokenizer, SimpleVectorDB = _import_apt_components(apt_repo_path)

    emb_dev = torch.device(
        embedding_device
        if (torch.cuda.is_available() and "cuda" in str(embedding_device).lower())
        else "cpu"
    )
    if metric != "cosine":
        raise ValueError("Only cosine similarity is currently supported for embedding bias.")

    if tokenizer_ckpt:
        tokenizer = APTTokenizer.from_pretrained(tokenizer_ckpt)
    else:
        tokenizer = APTTokenizer.from_pretrained()
    tokenizer = tokenizer.to(emb_dev).eval()

    ok_names: List[str] = []
    skipped: List[str] = []
    emb_list: List[torch.Tensor] = []

    it = names
    if progress and tqdm is not None:
        it = tqdm(names, total=len(names), desc="Similarity embeddings", dynamic_ncols=True)

    for name in it:
        pdb_path = db.name_to_path[name]
        try:
            try:
                coords_np = read_pdb_coords(pdb_path, ca_only=True).astype(np.float32)
            except Exception:
                coords_np = read_pdb_coords(pdb_path, ca_only=False).astype(np.float32)
            # APT tokenization can fail on very long chains; keep a fixed-size
            # representative point cloud to stabilize embedding generation.
            if coords_np.shape[0] > int(max_points):
                ds_idx = np.linspace(
                    0, coords_np.shape[0] - 1, int(max_points), dtype=np.int64
                )
                coords_np = coords_np[ds_idx]
            coords = torch.tensor(coords_np, dtype=torch.float32, device=emb_dev)
            emb = tokenizer.embed(
                coords,
                ntoks=int(ntoks),
                canonicalize=True,
                preprocess=True,
                preprocess_scale=10.0,
            )
            emb = emb.detach().to(dtype=torch.float32, device="cpu")
            if emb.ndim != 2 or emb.shape[0] != 1:
                raise ValueError(f"Unexpected embedding shape for {name}: {tuple(emb.shape)}")
            ok_names.append(name)
            emb_list.append(emb[0])
        except Exception:
            skipped.append(name)

    if not ok_names:
        raise RuntimeError(
            "Failed to generate embeddings for all proteins in the selected set."
        )

    emb_mat = torch.stack(emb_list, dim=0)
    index = EmbeddingSimilarityIndex(
        names=ok_names,
        embeddings=emb_mat,
        simple_vector_db_cls=SimpleVectorDB,
        metric=metric,
    )
    return index, skipped


class LRUCache:
    def __init__(self, maxsize: int):
        self.maxsize = int(maxsize)
        self._d: Dict[Any, Any] = {}
        self._order: List[Any] = []

    def get(self, key):
        if key not in self._d:
            return None
        # refresh order
        try:
            self._order.remove(key)
        except ValueError:
            pass
        self._order.append(key)
        return self._d[key]

    def put(self, key, value):
        if key in self._d:
            self._d[key] = value
            try:
                self._order.remove(key)
            except ValueError:
                pass
            self._order.append(key)
            return
        # evict
        if len(self._order) >= self.maxsize:
            old = self._order.pop(0)
            self._d.pop(old, None)
        self._d[key] = value
        self._order.append(key)

    def __len__(self):
        return len(self._order)


# ----------------------------- Protein DB (lazy) -----------------------------

class ProteinDB:
    """
    Lazy loader of PDB coords and scorer objects, to avoid loading the entire DB into memory.
    """
    def __init__(self, name_to_path: Dict[str, str], device: torch.device):
        self.name_to_path = dict(name_to_path)
        self.device = device
        self._coords_cache: Dict[str, np.ndarray] = {}
        self._scorer_cache: Dict[str, "FixedAwareScorer"] = {}

    def names(self) -> List[str]:
        return list(self.name_to_path.keys())

    def has(self, name: str) -> bool:
        return name in self.name_to_path

    def coords(self, name: str) -> np.ndarray:
        if name in self._coords_cache:
            return self._coords_cache[name]
        path = self.name_to_path[name]
        c = read_pdb_coords(path, ca_only=False).astype(np.float32)
        self._coords_cache[name] = c
        return c

    def scorer(self, name: str, shape, voxel, F_filter) -> "FixedAwareScorer":
        if name in self._scorer_cache:
            return self._scorer_cache[name]
        coords_np = self.coords(name)
        s = FixedAwareScorer(coords_np, shape, voxel, F_filter, self.device).to(self.device)
        self._scorer_cache[name] = s
        return s


# ----------------------------- Fixed-aware scorer -----------------------------

class FixedAwareScorer(torch.nn.Module):
    """
    Scores a moving protein against target A with a frozen complex P_fixed present.

    Returns:
      best_score over translations (per orientation in batch)
      best translation index (z,y,x)
    """
    def __init__(
        self,
        coords_np: np.ndarray,
        shape: Tuple[int, int, int],
        voxel: Tuple[float, float, float],
        F_filter: torch.Tensor,  # complex64 (nz,ny,nx)
        device: torch.device,
    ):
        super().__init__()
        coords = coords_np.astype(np.float32)
        coords = coords - coords.mean(axis=0, keepdims=True)
        self.register_buffer("coords_centered", torch.tensor(coords, dtype=torch.float32, device=device))
        self.register_buffer("F_filter", F_filter.to(device))
        self.nz, self.ny, self.nx = shape
        self.dx, self.dy, self.dz = voxel
        self.N_total = float(self.nz * self.ny * self.nx)

    @torch.no_grad()
    def render_filtered_map_origin(self, angles_rad: torch.Tensor) -> torch.Tensor:
        """
        Render filtered probe map at origin (zero translation), real-space.
        angles_rad: (3,) float32
        """
        angles = angles_rad.view(1, 3)
        R = euler_zyz_matrix_torch(angles)[0]  # (3,3)
        coords_rot = self.coords_centered @ R.T
        occ = project_atoms_to_grid_soft_torch(
            coords_rot.view(1, -1, 3), (self.nz, self.ny, self.nx), (self.dx, self.dy, self.dz)
        )[0]
        FH = torch.fft.fftn(occ, dim=(0, 1, 2)) * self.F_filter
        p = torch.fft.ifftn(FH, dim=(0, 1, 2)).real
        return p.to(torch.float32)

    @torch.no_grad()
    def render_occ_origin(self, angles_rad: torch.Tensor) -> torch.Tensor:
        """
        Render *unfiltered* probe occupancy map at origin (zero translation), real-space.
        This is used for steric/overlap checks independent of the scoring filter.
        angles_rad: (3,) float32
        """
        angles = angles_rad.view(1, 3)
        R = euler_zyz_matrix_torch(angles)[0]  # (3,3)
        coords_rot = self.coords_centered @ R.T
        occ = project_atoms_to_grid_soft_torch(
            coords_rot.view(1, -1, 3), (self.nz, self.ny, self.nx), (self.dx, self.dy, self.dz)
        )[0]
        return occ.to(torch.float32)


    def forward(
        self,
        angles_batch: torch.Tensor,       # (B,3)
        FA: torch.Tensor,                 # (nz,ny,nx) complex64 (FFT of A_masked)
        PF: torch.Tensor,                 # (nz,ny,nx) complex64 (FFT of P_fixed) or zeros
        dotA_fixed: torch.Tensor,         # scalar float
        norm_fixed2: torch.Tensor,        # scalar float
        # steric control (excluded-volume); independent of corr_mode filter
        PF_steric: Optional[torch.Tensor] = None,  # (nz,ny,nx) complex64 FFT(forbid_fixed) or None
        steric_hard: bool = False,
        steric_eps: float = 1e-3,
        # soft steric penalty (allows closer contacts without hard-rejecting)
        steric_weight: float = 0.0,
        steric_thresh: float = 0.0,
        steric_power: float = 1.0,
        # overlap/clash control (prevents stacking)
        clash_hard: bool = True,
        clash_thresh: float = 0.85,
        clash_weight: float = 0.0,
        clash_power: float = 2.0,
        eps: float = 1e-8,
    ):
        B = angles_batch.shape[0]

        # rotate coords
        R = euler_zyz_matrix_torch(angles_batch)                           # (B,3,3)
        coords = self.coords_centered.unsqueeze(0).expand(B, -1, -1)       # (B,N,3)
        coords_rot = torch.bmm(coords, R.transpose(1, 2))                  # (B,N,3)

        # voxelize
        occ = project_atoms_to_grid_soft_torch(
            coords_rot, (self.nz, self.ny, self.nx), (self.dx, self.dy, self.dz)
        )                                                                  # (B,nz,ny,nx)

        # filtered probe in Fourier
        F_occ = torch.fft.fftn(occ, dim=(1, 2, 3))

        # steric (excluded-volume) clash map: probe occupancy falling into forbidden region
        # Compute if either hard masking OR soft penalty is enabled.
        clash_map = None
        if (PF_steric is not None) and (steric_hard or (float(steric_weight) > 0.0)):
            clash_map = torch.fft.ifftn(torch.conj(PF_steric)[None, ...] * F_occ, dim=(1, 2, 3)).real
            # numerical noise can produce tiny negatives
            clash_map = torch.relu(clash_map)

        FH = F_occ * self.F_filter[None, ...]

        # ||P_new||^2 via Parseval
        norm_new2 = torch.sum(torch.abs(FH) ** 2, dim=(1, 2, 3)) / self.N_total  # (B,)

        # overlap map ov(T) = <P_fixed, P_new(T)>
        ov = torch.fft.ifftn(torch.conj(PF)[None, ...] * FH, dim=(1, 2, 3)).real  # (B,nz,ny,nx)

        # denom(T) = sqrt( ||P_fixed||^2 + ||P_new||^2 + 2*ov(T) )
        den = (norm_fixed2 + norm_new2[:, None, None, None] + 2.0 * ov).clamp(min=eps).sqrt()

        # numerator(T) = dot(A,P_fixed) + <A, P_new(T)>
        num = torch.fft.ifftn(torch.conj(FA)[None, ...] * FH, dim=(1, 2, 3)).real
        num = num + dotA_fixed

        score = num / den  # (B,nz,ny,nx)

        # hard steric masking (any mass in forbidden region)
        if steric_hard and (clash_map is not None):
            score = torch.where(
                clash_map > float(steric_eps),
                torch.full_like(score, -1e9),
                score,
            )

        # soft steric penalty: subtract a smooth penalty that increases with steric overlap.
        # We normalize by probe mass (sum of occupancy) to make penalty scale roughly
        # comparable across proteins and orientations.
        if (float(steric_weight) > 0.0) and (clash_map is not None):
            probe_mass = torch.sum(occ, dim=(1, 2, 3)).clamp(min=eps)  # (B,)
            clash_frac = clash_map / probe_mass[:, None, None, None]
            pen = torch.relu(clash_frac - float(steric_thresh))
            if float(steric_power) != 1.0:
                pen = pen ** float(steric_power)
            score = score - float(steric_weight) * pen

        # overlap/clash suppression (prevents stacking)
        if (clash_hard or clash_weight > 0.0) and float(norm_fixed2.item()) > 0.0:
            ov_pos = torch.relu(ov)
            overlap_frac = ov_pos / (norm_new2[:, None, None, None] + eps)
            if clash_hard:
                score = torch.where(overlap_frac > clash_thresh,
                                    torch.full_like(score, -1e9),
                                    score)
            elif clash_weight > 0.0:
                pen = torch.relu(overlap_frac - clash_thresh)
                if clash_power != 1.0:
                    pen = pen ** clash_power
                score = score - float(clash_weight) * pen

        # best translation per orientation
        flat = score.reshape(B, -1)
        best_score, flat_idx = torch.max(flat, dim=1)

        nyx = self.ny * self.nx
        z = flat_idx // nyx
        rem = flat_idx - z * nyx
        y = rem // self.nx
        x = rem - y * self.nx
        idxs = torch.stack([z, y, x], dim=1).to(torch.int64)

        return best_score.to(torch.float32), idxs


# ----------------------------- Docking primitives -----------------------------

@torch.no_grad()
def place_component_with_sign_choice(
    p0: torch.Tensor,                 # (nz,ny,nx) filtered probe map at origin
    shift_vox: Tuple[int, int, int],  # signed shift (dz,dy,dx)
    A_masked: torch.Tensor,
    P_fixed: torch.Tensor,
    *,
    occ0: Optional[torch.Tensor] = None,          # (nz,ny,nx) unfiltered occupancy at origin
    forbid_fixed: Optional[torch.Tensor] = None,  # (nz,ny,nx) real-space forbidden region (dilated occupancy)
    steric_hard: bool = False,
    steric_eps: float = 1e-3,
    steric_weight: float = 0.0,
    steric_thresh: float = 0.0,
    steric_power: float = 1.0,
) -> Tuple[torch.Tensor, int]:
    """
    Choose roll direction (+shift vs -shift) that yields higher corr_total after adding to P_fixed,
    *while preferring steric-safe choices* if forbid_fixed/occ0 are provided.

    Returns (placed_filtered_map, roll_sign).
      roll_sign=+1 => roll by (+shift_vox)
      roll_sign=-1 => roll by (-shift_vox)
    """
    dz, dy, dx = shift_vox
    shifts_minus = (-dz, -dy, -dx)
    shifts_plus  = ( dz,  dy,  dx)

    cand_minus = torch.roll(p0, shifts=shifts_minus, dims=(0, 1, 2))
    cand_plus  = torch.roll(p0, shifts=shifts_plus,  dims=(0, 1, 2))

    ok_minus = True
    ok_plus = True
    clash_minus = None
    clash_plus = None

    if (occ0 is not None) and (forbid_fixed is not None):
        occ_minus = torch.roll(occ0, shifts=shifts_minus, dims=(0, 1, 2))
        occ_plus  = torch.roll(occ0, shifts=shifts_plus,  dims=(0, 1, 2))
        # Scalar measure: how much probe occupancy falls into the frozen forbidden region.
        clash_minus = torch.sum(forbid_fixed * occ_minus)
        clash_plus  = torch.sum(forbid_fixed * occ_plus)

        if bool(steric_hard):
            ok_minus = float(clash_minus.item()) <= float(steric_eps)
            ok_plus  = float(clash_plus.item())  <= float(steric_eps)

            # If only one sign is steric-safe, take it immediately.
            if ok_minus and (not ok_plus):
                return cand_minus, -1
            if ok_plus and (not ok_minus):
                return cand_plus, +1

            # If neither is safe, fall back to the smaller violation.
            if (not ok_minus) and (not ok_plus):
                if float(clash_plus.item()) < float(clash_minus.item()):
                    return cand_plus, +1
                else:
                    return cand_minus, -1

    def corr(P):
        num = torch.sum(A_masked * P)
        den = torch.sqrt(torch.sum(P * P) + 1e-8)
        return num / den

    s_minus = corr(P_fixed + cand_minus)
    s_plus  = corr(P_fixed + cand_plus)

    # If soft steric penalty is enabled, incorporate it into the sign choice.
    if (clash_minus is not None) and (clash_plus is not None) and (float(steric_weight) > 0.0):
        mass = float(torch.sum(occ0).clamp(min=1e-8).item()) if occ0 is not None else 1.0
        cm = float(clash_minus.item()) / mass
        cp = float(clash_plus.item()) / mass
        pm = max(0.0, cm - float(steric_thresh))
        pp = max(0.0, cp - float(steric_thresh))
        if float(steric_power) != 1.0:
            pm = pm ** float(steric_power)
            pp = pp ** float(steric_power)
        s_minus = s_minus - float(steric_weight) * pm
        s_plus  = s_plus  - float(steric_weight) * pp

    if float(s_minus) >= float(s_plus):
        return cand_minus, -1
    else:
        return cand_plus, +1


@torch.no_grad()
def dock_two_stage_with_fixed(
    scorer: FixedAwareScorer,
    *,
    FA: torch.Tensor,
    PF: torch.Tensor,
    dotA_fixed: torch.Tensor,
    norm_fixed2: torch.Tensor,
    PF_steric: Optional[torch.Tensor] = None,
    steric_hard: bool = False,
    steric_eps: float = 1e-3,
    steric_weight: float = 0.0,
    steric_thresh: float = 0.0,
    steric_power: float = 1.0,
    shape: Tuple[int, int, int],
    voxel: Tuple[float, float, float],
    deg_fine: float,
    deg_coarse: Optional[float],
    top_k: int,
    batch_size: int,
    clash_hard: bool,
    clash_thresh: float,
    clash_weight: float,
    clash_power: float,
) -> BestFit:
    if deg_coarse is None:
        deg_coarse = 2.0 * deg_fine

    nz, ny, nx = shape
    dx, dy, dz = voxel
    dev = scorer.coords_centered.device

    # ---- coarse ----
    eulers_coarse = euler_grid(deg_coarse).astype(np.float32)
    Nc = eulers_coarse.shape[0]
    coarse_corrs = np.empty(Nc, dtype=np.float32)

    best_corr = -1e9
    best_ang = (0.0, 0.0, 0.0)
    best_idx = (0, 0, 0)

    for start in range(0, Nc, batch_size):
        end = min(start + batch_size, Nc)
        angles_np = eulers_coarse[start:end]
        angles = torch.tensor(angles_np, dtype=torch.float32, device=dev)

        corrs, idxs = scorer(
            angles, FA, PF, dotA_fixed, norm_fixed2,
            PF_steric=PF_steric,
            steric_hard=steric_hard,
            steric_eps=steric_eps,
            steric_weight=steric_weight,
            steric_thresh=steric_thresh,
            steric_power=steric_power,
            clash_hard=clash_hard,
            clash_thresh=clash_thresh,
            clash_weight=clash_weight,
            clash_power=clash_power,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()

        corrs_np = corrs.detach().cpu().numpy().astype(np.float32)
        coarse_corrs[start:end] = corrs_np

        bi = int(np.argmax(corrs_np))
        bc = float(corrs_np[bi])
        if bc > best_corr:
            best_corr = bc
            best_ang = tuple(float(v) for v in angles_np[bi])
            zi, yi, xi = idxs[bi].tolist()
            best_idx = (int(zi), int(yi), int(xi))

    # ---- fine candidates around top_k coarse ----
    top_k_eff = min(top_k, Nc)
    top_idx = np.argpartition(coarse_corrs, -top_k_eff)[-top_k_eff:]
    top_idx = top_idx[np.argsort(coarse_corrs[top_idx])[::-1]]

    fine_set_deg = set()
    df = float(deg_fine)
    eulers_coarse_deg = np.rad2deg(eulers_coarse)
    for ic in top_idx:
        psi_c, theta_c, phi_c = eulers_coarse_deg[ic]
        for dpsi in (-df, 0.0, df):
            psi = (psi_c + dpsi) % 360.0
            for dtheta in (-df, 0.0, df):
                theta = theta_c + dtheta
                if theta < 0.0 or theta > 180.0:
                    continue
                for dphi in (-df, 0.0, df):
                    phi = (phi_c + dphi) % 360.0
                    psi_s = (round(psi / df) * df) % 360.0
                    theta_s = round(theta / df) * df
                    phi_s = (round(phi / df) * df) % 360.0
                    if 0.0 <= theta_s <= 180.0:
                        fine_set_deg.add((psi_s, theta_s, phi_s))

    fine_list_deg = np.array(sorted(fine_set_deg), dtype=np.float32) if fine_set_deg else np.empty((0, 3), dtype=np.float32)
    eulers_fine = np.deg2rad(fine_list_deg).astype(np.float32)
    Nf = eulers_fine.shape[0]

    # ---- fine ----
    for start in range(0, Nf, batch_size):
        end = min(start + batch_size, Nf)
        angles_np = eulers_fine[start:end]
        angles = torch.tensor(angles_np, dtype=torch.float32, device=dev)

        corrs, idxs = scorer(
            angles, FA, PF, dotA_fixed, norm_fixed2,
            PF_steric=PF_steric,
            steric_hard=steric_hard,
            steric_eps=steric_eps,
            steric_weight=steric_weight,
            steric_thresh=steric_thresh,
            steric_power=steric_power,
            clash_hard=clash_hard,
            clash_thresh=clash_thresh,
            clash_weight=clash_weight,
            clash_power=clash_power,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()

        corrs_np = corrs.detach().cpu().numpy().astype(np.float32)
        bi = int(np.argmax(corrs_np))
        bc = float(corrs_np[bi])
        if bc > best_corr:
            best_corr = bc
            best_ang = tuple(float(v) for v in angles_np[bi])
            zi, yi, xi = idxs[bi].tolist()
            best_idx = (int(zi), int(yi), int(xi))

    dz_vox, dy_vox, dx_vox = wrap_voxel_shift(best_idx, (nz, ny, nx))
    shift_ang = (dx * dx_vox, dy * dy_vox, dz * dz_vox)

    return BestFit(
        corr=float(best_corr),
        euler_rad=best_ang,
        shift_vox=(dz_vox, dy_vox, dx_vox),
        shift_ang=shift_ang,
    )


# ----------------------------- Docking Engine -----------------------------

class DockingEngine:
    def __init__(
        self,
        em_map,
        db: ProteinDB,
        *,
        res: float,
        cutoff: float,
        corr_mode: int,
        deg_fine: float,
        deg_coarse: Optional[float],
        top_k: int,
        batch_size: int,
        # clash params
        clash_hard: bool,
        clash_thresh: float,
        clash_weight: float,
        clash_power: float,
        # steric params (excluded-volume)
        steric_hard: bool = False,
        steric_radius: float = 2.0,
        steric_eps: float = 1e-3,
        steric_weight: float = 0.0,
        steric_thresh: float = 0.0,
        steric_power: float = 1.0,
        # caches
        p0_cache_size: int = 16,
        dock_cache_size: int = 2048,
    ):
        self.em_map = em_map
        self.db = db
        self.dev = db.device

        self.res = float(res)
        self.cutoff = float(cutoff)
        self.corr_mode = int(corr_mode)
        self.deg_fine = float(deg_fine)
        self.deg_coarse = float(deg_coarse) if deg_coarse is not None else None
        self.top_k = int(top_k)
        self.batch_size = int(batch_size)

        self.clash_hard = bool(clash_hard)
        self.clash_thresh = float(clash_thresh)
        self.clash_weight = float(clash_weight)
        self.clash_power = float(clash_power)

        # steric params
        self.steric_hard = bool(steric_hard)
        self.steric_radius = float(steric_radius)
        self.steric_eps = float(steric_eps)
        self.steric_weight = float(steric_weight)
        self.steric_thresh = float(steric_thresh)
        self.steric_power = float(steric_power)

        # target prep
        FA, F_filter, mask, A_normed = prepare_target_torch(
            em_map, self.res, self.cutoff, self.corr_mode, self.dev
        )
        self.FA = FA.to(torch.complex64)
        self.F_filter = F_filter.to(torch.complex64)
        self.A_masked = (A_normed * mask).to(torch.float32)  # (nz,ny,nx)
        self.shape = em_map.data.shape
        self.voxel = em_map.voxel

        # precompute FFT(kernel) for steric exclusion / penalty (if enabled)
        self.F_steric_kernel: Optional[torch.Tensor] = None
        if (self.steric_radius > 0.0) and (self.steric_hard or (self.steric_weight > 0.0)):
            self.F_steric_kernel = build_sphere_kernel_fft(self.shape, self.voxel, self.steric_radius, self.dev)

        # caches
        self.p0_cache = LRUCache(p0_cache_size)       # key=(name, angles_key) -> filtered map at origin
        self.occ0_cache = LRUCache(p0_cache_size)     # key=(name, angles_key) -> unfiltered occupancy at origin
        self.dock_cache = LRUCache(dock_cache_size)   # key=(frozen_key, protein_name, deg_fine_used)

    @staticmethod
    def _angles_key(euler_rad: Tuple[float, float, float]) -> Tuple[int, int, int]:
        # store in millidegrees for stable hashing
        return tuple(int(round(math.degrees(a) * 1000.0)) for a in euler_rad)

    @staticmethod
    def _frozen_key(frozen: Tuple[FrozenPlacement, ...]) -> Tuple:
        out = []
        for fp in frozen:
            out.append((
                fp.name,
                DockingEngine._angles_key(fp.fit.euler_rad),
                tuple(int(x) for x in fp.fit.shift_vox),
                int(fp.roll_sign),
            ))
        return tuple(out)

    @torch.no_grad()
    def get_scorer(self, name: str) -> FixedAwareScorer:
        return self.db.scorer(name, self.shape, self.voxel, self.F_filter)

    @torch.no_grad()
    def get_p0(self, name: str, euler_rad: Tuple[float, float, float]) -> torch.Tensor:
        k = (name, self._angles_key(euler_rad))
        v = self.p0_cache.get(k)
        if v is not None:
            return v
        scorer = self.get_scorer(name)
        angles = torch.tensor(euler_rad, dtype=torch.float32, device=self.dev)
        p0 = scorer.render_filtered_map_origin(angles)  # (nz,ny,nx)
        self.p0_cache.put(k, p0)
        return p0

    @torch.no_grad()
    def get_occ0(self, name: str, euler_rad: Tuple[float, float, float]) -> torch.Tensor:
        """Cached unfiltered occupancy map at origin for a given (name, orientation)."""
        k = (name, self._angles_key(euler_rad))
        v = self.occ0_cache.get(k)
        if v is not None:
            return v
        scorer = self.get_scorer(name)
        angles = torch.tensor(euler_rad, dtype=torch.float32, device=self.dev)
        occ0 = scorer.render_occ_origin(angles)  # (nz,ny,nx)
        self.occ0_cache.put(k, occ0)
        return occ0


    @torch.no_grad()
    def build_P_fixed(self, frozen: Tuple[FrozenPlacement, ...]) -> torch.Tensor:
        P = torch.zeros(self.shape, dtype=torch.float32, device=self.dev)
        for fp in frozen:
            p0 = self.get_p0(fp.name, fp.fit.euler_rad)
            dz, dy, dx = fp.fit.shift_vox
            if fp.roll_sign == -1:
                shifts = (-dz, -dy, -dx)
            else:
                shifts = (dz, dy, dx)
            P = P + torch.roll(p0, shifts=shifts, dims=(0, 1, 2))
        return P

    @torch.no_grad()
    def fixed_context(self, frozen: Tuple[FrozenPlacement, ...]):
        P_fixed = self.build_P_fixed(frozen)
        norm_fixed2 = torch.sum(P_fixed * P_fixed)
        if float(norm_fixed2.item()) > 0.0:
            dotA_fixed = torch.sum(self.A_masked * P_fixed)
            corr_before = float((dotA_fixed / (torch.sqrt(norm_fixed2) + 1e-8)).item())
        else:
            dotA_fixed = torch.tensor(0.0, device=self.dev)
            corr_before = 0.0
        PF = torch.fft.fftn(P_fixed, dim=(0, 1, 2)).to(torch.complex64)

        # Steric exclusion: build FFT(forbidden region) from unfiltered occupancy, dilated by a sphere kernel.
        PF_steric: Optional[torch.Tensor] = None
        if (self.F_steric_kernel is not None) and len(frozen) > 0:
            O_fixed = torch.zeros(self.shape, dtype=torch.float32, device=self.dev)
            for fp in frozen:
                occ0 = self.get_occ0(fp.name, fp.fit.euler_rad)
                dz, dy, dx = fp.fit.shift_vox
                if fp.roll_sign == -1:
                    shifts = (-dz, -dy, -dx)
                else:
                    shifts = (dz, dy, dx)
                O_fixed = O_fixed + torch.roll(occ0, shifts=shifts, dims=(0, 1, 2))

            OF = torch.fft.fftn(O_fixed, dim=(0, 1, 2)).to(torch.complex64)
            PF_steric = OF * self.F_steric_kernel

        return P_fixed, PF, dotA_fixed, norm_fixed2, corr_before, PF_steric

    @torch.no_grad()
    def dock_candidate(self, frozen: Tuple[FrozenPlacement, ...], protein_name: str, deg_fine_override: Optional[float] = None) -> BestFit:
        df = float(deg_fine_override) if deg_fine_override is not None else self.deg_fine
        key = (self._frozen_key(frozen), protein_name, int(round(df * 1000)))
        hit = self.dock_cache.get(key)
        if hit is not None:
            return hit

        _P_fixed, PF, dotA_fixed, norm_fixed2, _corr_before, PF_steric = self.fixed_context(frozen)
        scorer = self.get_scorer(protein_name)

        fit = dock_two_stage_with_fixed(
            scorer,
            FA=self.FA,
            PF=PF,
            dotA_fixed=dotA_fixed,
            norm_fixed2=norm_fixed2,
            PF_steric=PF_steric,
            steric_hard=self.steric_hard,
            steric_eps=self.steric_eps,
            steric_weight=self.steric_weight,
            steric_thresh=self.steric_thresh,
            steric_power=self.steric_power,
            shape=self.shape,
            voxel=self.voxel,
            deg_fine=df,
            deg_coarse=self.deg_coarse,
            top_k=self.top_k,
            batch_size=self.batch_size,
            clash_hard=self.clash_hard,
            clash_thresh=self.clash_thresh,
            clash_weight=self.clash_weight,
            clash_power=self.clash_power,
        )
        self.dock_cache.put(key, fit)
        return fit

    @torch.no_grad()
    def freeze_current(self, frozen: Tuple[FrozenPlacement, ...], current: CurrentPlacement) -> Tuple[Tuple[FrozenPlacement, ...], float]:
        P_fixed, _PF, _dotA, _n2, _corr_before, PF_steric = self.fixed_context(frozen)
        p0 = self.get_p0(current.name, current.fit.euler_rad)
        occ0 = self.get_occ0(current.name, current.fit.euler_rad)

        forbid_fixed = None
        if (PF_steric is not None) and (self.steric_hard or (self.steric_weight > 0.0)):
            # Real-space forbidden region (dilated occupancy). Only computed at freeze-time (rare).
            forbid_fixed = torch.fft.ifftn(PF_steric, dim=(0, 1, 2)).real
            forbid_fixed = torch.relu(forbid_fixed)

        placed, roll_sign = place_component_with_sign_choice(
            p0,
            current.fit.shift_vox,
            self.A_masked,
            P_fixed,
            occ0=occ0,
            forbid_fixed=forbid_fixed,
            steric_hard=self.steric_hard,
            steric_eps=self.steric_eps,
            steric_weight=self.steric_weight,
            steric_thresh=self.steric_thresh,
            steric_power=self.steric_power,
        )
        P_next = P_fixed + placed
        corr_total = float((torch.sum(self.A_masked * P_next) / (torch.sqrt(torch.sum(P_next * P_next)) + 1e-8)).item())
        new_fp = FrozenPlacement(name=current.name, fit=current.fit, roll_sign=roll_sign)
        return frozen + (new_fp,), corr_total


# ----------------------------- Proposal policy -----------------------------
class ProposalPolicy:
    def __init__(
        self,
        all_names: List[str],
        graph: Optional[Any],
        similarity_index: Optional[EmbeddingSimilarityIndex],
        rng: random.Random,
        init_k: int,
        replace_k: int,
        tm_power: float = 1.0,
        graph_eps: float = 0.05,
        similarity_mode: str = "off",
        similarity_threshold: float = 0.7,
        similarity_weight: float = 5.0,
        similarity_power: float = 1.0,
        similarity_eps: float = 0.0,
        similarity_warmup_iters: int = 0,
        similarity_anchor_source: str = "current",
        similarity_history_topk: int = 32,
        similarity_seed_anchors: Optional[List[str]] = None,
        similarity_order_mode: str = "weighted",
        similarity_seed_first: bool = False,
    ):
        """
        all_names : list of all protein names in DB
        graph     : dict[name] -> list[(tm_score, neighbor_name)]
        tm_power  : neighbors are weighted by tm_score**tm_power
        graph_eps : probability of ignoring graph and sampling uniformly
        """
        self.all_names = list(all_names)
        self.graph = graph
        self.similarity_index = similarity_index
        self.rng = rng
        self.init_k = int(init_k)
        self.replace_k = int(replace_k)
        self.tm_power = float(tm_power)
        self.graph_eps = float(graph_eps)
        self.similarity_mode = str(similarity_mode)
        self.similarity_threshold = float(similarity_threshold)
        self.similarity_weight = float(similarity_weight)
        self.similarity_power = float(similarity_power)
        self.similarity_eps = float(similarity_eps)
        self.similarity_warmup_iters = max(0, int(similarity_warmup_iters))
        self.similarity_anchor_source = str(similarity_anchor_source)
        self.similarity_history_topk = max(1, int(similarity_history_topk))
        raw_seed = [str(x) for x in (similarity_seed_anchors or []) if str(x)]
        self.similarity_seed_anchors = [nm for nm in self._unique_names(raw_seed) if nm in self.all_names]
        self.similarity_order_mode = str(similarity_order_mode)
        self.similarity_seed_first = bool(similarity_seed_first)
        self._iter_idx = 0
        self._history_state_best: Dict[Tuple[str, ...], float] = {}
        self._history_anchor_cache: List[str] = []
        self._history_cache_dirty = True
        if self.similarity_mode not in {"off", "more", "less"}:
            raise ValueError(
                f"similarity_mode must be one of off|more|less (got {self.similarity_mode})"
            )
        if self.similarity_anchor_source not in {"current", "history", "hybrid", "seed"}:
            raise ValueError(
                "similarity_anchor_source must be one of "
                f"current|history|hybrid|seed (got {self.similarity_anchor_source})"
            )
        if self.similarity_order_mode not in {"weighted", "ranked"}:
            raise ValueError(
                "similarity_order_mode must be one of "
                f"weighted|ranked (got {self.similarity_order_mode})"
            )
        if self.similarity_anchor_source == "seed" and len(self.similarity_seed_anchors) == 0:
            raise ValueError(
                "similarity_anchor_source='seed' requires at least one seed anchor "
                "(set via --proposal-seed-top-monomer or --proposal-seed-protein)."
            )

    # ---- basic helpers ----

    def set_iteration(self, iteration: int) -> None:
        self._iter_idx = int(iteration)

    def observe_terminal_state(self, terminal_state: State, reward: float) -> None:
        if self.similarity_anchor_source not in {"history", "hybrid"}:
            return
        if terminal_state.current is not None:
            return
        if len(terminal_state.frozen) == 0:
            return

        sig = tuple(fp.name for fp in terminal_state.frozen)
        prev = self._history_state_best.get(sig)
        rew = float(reward)
        if (prev is None) or (rew > (prev + 1e-12)):
            self._history_state_best[sig] = rew
            self._history_cache_dirty = True

    def _history_anchors(self) -> List[str]:
        if self.similarity_anchor_source not in {"history", "hybrid"}:
            return []
        if (not self._history_cache_dirty) and self._history_anchor_cache:
            return list(self._history_anchor_cache)
        if not self._history_state_best:
            self._history_anchor_cache = []
            self._history_cache_dirty = False
            return []

        ranked = sorted(
            self._history_state_best.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )[: self.similarity_history_topk]
        anchors: List[str] = []
        seen: Set[str] = set()
        for names, _reward in ranked:
            for nm in names:
                if nm not in seen:
                    seen.add(nm)
                    anchors.append(nm)
        self._history_anchor_cache = anchors
        self._history_cache_dirty = False
        return list(anchors)

    @staticmethod
    def _unique_names(names: List[str]) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for nm in names:
            if nm in seen:
                continue
            seen.add(nm)
            out.append(nm)
        return out

    def _effective_similarity_anchors(self, anchors: List[str]) -> List[str]:
        local = self._unique_names([str(x) for x in anchors if x])
        if self.similarity_anchor_source == "seed":
            return self.similarity_seed_anchors if self.similarity_seed_anchors else local
        if self.similarity_anchor_source == "current":
            return local

        hist = self._history_anchors()
        if self.similarity_anchor_source == "history":
            return hist if hist else local
        return self._unique_names(hist + local)

    def _select_candidates(self, items: List[str], weights: List[float], k: int) -> List[str]:
        if k <= 0 or not items:
            return []
        if self.similarity_order_mode == "ranked":
            ranked = sorted(
                zip(items, weights),
                key=lambda p: (-float(p[1]), p[0]),
            )
            return [nm for (nm, _w) in ranked[: min(int(k), len(ranked))]]
        return self._weighted_sample_unique(items, weights, k)

    def _uniform_sample_unique(self, available: Set[str], k: int) -> List[str]:
        if k <= 0 or not available:
            return []
        arr = list(available)
        self.rng.shuffle(arr)
        return arr[:k]

    def _neighbors(self, name: str) -> List[Tuple[str, float]]:
        """
        Return list of (neighbor_name, weight) for a single protein.
        If no graph or no entry, returns [].
        """
        if self.graph is None:
            return []
        if isinstance(self.graph, FoldseekClusterGraph):
            raw = self.graph.neighbors(name)
        else:
            raw = self.graph.get(name, [])
        out: List[Tuple[str, float]] = []
        for tm, nb in raw:
            try:
                w = float(tm)
            except Exception:
                continue
            if w <= 0:
                continue
            if self.tm_power != 1.0:
                w = w ** self.tm_power
            out.append((nb, w))
        return out

    def _apply_similarity_bias(
        self,
        items: List[str],
        base_weights: List[float],
        anchors: List[str],
    ) -> List[float]:
        weights = [max(float(w), 0.0) for w in base_weights]
        if (
            self.similarity_index is None
            or self.similarity_mode == "off"
            or self.similarity_weight <= 0.0
            or self._iter_idx <= self.similarity_warmup_iters
            or (self.similarity_eps > 0.0 and self.rng.random() < self.similarity_eps)
        ):
            return weights

        active_anchors = self._effective_similarity_anchors(anchors)
        if len(active_anchors) == 0:
            return weights

        out: List[float] = []
        for name, w in zip(items, weights):
            score = self.similarity_index.aggregate_score(active_anchors, name, reduce="mean")
            if score is None:
                out.append(w)
                continue

            if self.similarity_mode == "more":
                delta = max(0.0, float(score) - self.similarity_threshold)
            else:
                delta = max(0.0, self.similarity_threshold - float(score))
            boost = 1.0 + self.similarity_weight * (delta ** self.similarity_power)
            out.append(w * boost)
        return out

    def _weighted_sample_unique(self, items: List[str], weights: List[float], k: int) -> List[str]:
        """
        Weighted sampling without replacement from given items.
        """
        if k <= 0 or not items:
            return []

        items = list(items)
        weights = [max(float(w), 0.0) for w in weights]
        out: List[str] = []
        for _ in range(min(k, len(items))):
            total = sum(weights)
            if total <= 0:
                break
            r = self.rng.random() * total
            cum = 0.0
            idx = 0
            for i, w in enumerate(weights):
                cum += w
                if r <= cum:
                    idx = i
                    break
            out.append(items.pop(idx))
            weights.pop(idx)
        return out

    # ---- proposals for a NEW slot ----

    def propose_for_new_slot(
        self,
        frozen_names: List[str],
        available: Set[str],
    ) -> List[str]:
        """
        Propose proteins for a NEW component slot.

        Uses graph neighbors of *all* frozen proteins if available,
        but with probability graph_eps (or if graph is missing) falls
        back to uniform sampling over available.
        """
        if not available:
            return []

        use_graph = not (
            self.graph is None
            or self.rng.random() < self.graph_eps
            or not frozen_names
        )

        items: List[str] = []
        wts: List[float] = []
        if use_graph:
            weights_by_protein: Dict[str, float] = {}
            avail_set = set(available)
            for fn in frozen_names:
                for nb, w in self._neighbors(fn):
                    if nb not in avail_set:
                        continue
                    weights_by_protein[nb] = weights_by_protein.get(nb, 0.0) + float(w)
            if weights_by_protein:
                items = list(weights_by_protein.keys())
                wts = [weights_by_protein[x] for x in items]

        if not items:
            items = list(available)
            wts = [1.0] * len(items)

        wts = self._apply_similarity_bias(items, wts, frozen_names)
        if (
            self.similarity_seed_first
            and len(frozen_names) == 0
            and len(self.similarity_seed_anchors) > 0
        ):
            for seed_nm in self.similarity_seed_anchors:
                if seed_nm not in available:
                    continue
                rem_items = [nm for nm in items if nm != seed_nm]
                rem_wts = [w for (nm, w) in zip(items, wts) if nm != seed_nm]
                tail = self._select_candidates(rem_items, rem_wts, max(0, self.init_k - 1))
                chosen = [seed_nm] + tail
                if len(chosen) < self.init_k:
                    extra_avail = available - set(chosen)
                    chosen.extend(self._uniform_sample_unique(extra_avail, self.init_k - len(chosen)))
                return chosen

        chosen = self._select_candidates(items, wts, self.init_k)

        # If we didn't get enough, fill with uniform random
        if len(chosen) < self.init_k:
            extra_avail = available - set(chosen)
            chosen.extend(self._uniform_sample_unique(extra_avail, self.init_k - len(chosen)))

        return chosen

    # ---- proposals for REPLACEMENTS ----

    def propose_replacements(
        self,
        current_name: str,
        available: Set[str],
        frozen_names: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Propose replacement proteins for the CURRENT protein.

        Uses graph neighbors of current_name if available, but with
        probability graph_eps (or if graph is missing) falls back to
        uniform sampling over available.
        """
        if not available:
            return []
        filtered = {n for n in available if n != current_name}
        if not filtered:
            return []

        use_graph = not (self.graph is None or self.rng.random() < self.graph_eps)

        items: List[str] = []
        wts: List[float] = []
        if use_graph:
            neigh = self._neighbors(current_name)
            for nb, w in neigh:
                if nb in filtered:
                    items.append(nb)
                    wts.append(float(w))

        if not items:
            items = list(filtered)
            wts = [1.0] * len(items)

        anchors = list(frozen_names or [])
        anchors.append(current_name)
        anchors = list(dict.fromkeys(anchors))
        wts = self._apply_similarity_bias(items, wts, anchors)
        chosen = self._select_candidates(items, wts, self.replace_k)

        # Fill if needed
        if len(chosen) < self.replace_k:
            extra_avail = {n for n in filtered if n not in chosen}
            chosen.extend(self._uniform_sample_unique(extra_avail, self.replace_k - len(chosen)))

        return chosen


# ----------------------------- MCTS Node -----------------------------

class Node:
    def __init__(self, state: State, parent: Optional["Node"] = None, action: Optional[Action] = None):
        self.state = state
        self.parent = parent
        self.action = action

        self.children: Dict[Action, "Node"] = {}
        self._actions: Optional[List[Action]] = None

        self.N = 0
        self.W = 0.0

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N > 0 else 0.0

    def is_terminal(self, n_components: int) -> bool:
        return (len(self.state.frozen) >= n_components) and (self.state.current is None)

    def actions(self, engine: DockingEngine, policy: ProposalPolicy, n_components: int, allow_reuse: bool) -> List[Action]:
        if self._actions is not None:
            return self._actions

        frozen_names = [fp.name for fp in self.state.frozen]
        used = set(frozen_names)

        if allow_reuse:
            available = set(policy.all_names)
        else:
            available = set(policy.all_names) - used

        acts: List[Action] = []
        if self.is_terminal(n_components):
            self._actions = acts
            return acts

        if self.state.current is None:
            frozen_names = [fp.name for fp in self.state.frozen]
            used = set(frozen_names)
            available = set(policy.all_names) if allow_reuse else (set(policy.all_names) - used)
            props = policy.propose_for_new_slot(frozen_names, available)
            acts.extend([("replace", n) for n in props])
        else:
            acts.append(("freeze", None))
            props = policy.propose_replacements(
                self.state.current.name,
                available,
                frozen_names=frozen_names,
            )
            acts.extend([("replace", n) for n in props])

        self._actions = acts
        return acts

    def fully_expanded(self, engine: DockingEngine, policy: ProposalPolicy, n_components: int, allow_reuse: bool) -> bool:
        return len(self.children) >= len(self.actions(engine, policy, n_components, allow_reuse))

    def best_child(self, c_uct: float) -> "Node":
        # UCT = Q + c * sqrt(log(Nparent)/Nchild)
        assert self.children
        logN = math.log(self.N + 1e-8)
        best = None
        best_val = -1e18
        for child in self.children.values():
            if child.N == 0:
                uct = float("inf")
            else:
                uct = child.Q + c_uct * math.sqrt(logN / child.N)
            if uct > best_val:
                best_val = uct
                best = child
        assert best is not None
        return best

    def expand(self, engine: DockingEngine, policy: ProposalPolicy, n_components: int, allow_reuse: bool, rollout_deg: Optional[float]) -> "Node":
        acts = self.actions(engine, policy, n_components, allow_reuse)
        # pick first untried action (simple; can randomize)
        for a in acts:
            if a not in self.children:
                new_state = apply_action(engine, self.state, a, allow_reuse, rollout_deg=rollout_deg, use_rollout_deg_for_replace=False)
                child = Node(new_state, parent=self, action=a)
                self.children[a] = child
                return child
        # should not happen
        return self


# ----------------------------- State transitions -----------------------------

@torch.no_grad()
def apply_action(
    engine: DockingEngine,
    state: State,
    action: Action,
    allow_reuse: bool,
    rollout_deg: Optional[float],
    use_rollout_deg_for_replace: bool,
) -> State:
    atype, name = action
    if atype == "freeze":
        assert state.current is not None, "freeze action requires a current protein"
        new_frozen, new_corr = engine.freeze_current(state.frozen, state.current)
        return State(frozen=new_frozen, corr_frozen=new_corr, current=None)

    assert atype == "replace"
    assert name is not None

    # enforce reuse rule for selecting a protein when replacing/choosing
    if (not allow_reuse) and any(fp.name == name for fp in state.frozen):
        # illegal; return unchanged (or could raise)
        return state

    df = rollout_deg if (use_rollout_deg_for_replace and rollout_deg is not None) else None
    fit = engine.dock_candidate(state.frozen, name, deg_fine_override=df)
    cur = CurrentPlacement(name=name, fit=fit)
    return State(frozen=state.frozen, corr_frozen=state.corr_frozen, current=cur)


@torch.no_grad()
def rollout(
    engine: DockingEngine,
    policy: ProposalPolicy,
    state: State,
    n_components: int,
    allow_reuse: bool,
    rollout_deg: Optional[float],
    rollout_k: int,
) -> Tuple[float, State, List[List[str]]]:
    """
    Simple rollout: for each remaining component, pick one (or best-of-k) protein,
    dock it (replace), then freeze immediately.
    """
    s = state
    rollout_prefixes: List[List[str]] = []
    while len(s.frozen) < n_components:
        if s.current is None:
            frozen_names = [fp.name for fp in s.frozen]
            used = set(frozen_names)
            available = set(policy.all_names) if allow_reuse else (set(policy.all_names) - used)

            # NEW: pass all frozen names, not just last
            props = policy.propose_for_new_slot(frozen_names, available)
            if not props:
                # no candidates
                break

            # pick best-of-k by predicted corr_total, using rollout_deg (coarser) if provided
            k = max(1, int(rollout_k))
            choices = props[:k] if len(props) >= k else props
            best_name = None
            best_fit = None
            best_corr = -1e18
            for nm in choices:
                fit = engine.dock_candidate(s.frozen, nm, deg_fine_override=rollout_deg)
                if fit.corr > best_corr:
                    best_corr = fit.corr
                    best_fit = fit
                    best_name = nm
            assert best_name is not None and best_fit is not None
            s = State(frozen=s.frozen, corr_frozen=s.corr_frozen, current=CurrentPlacement(best_name, best_fit))

        # freeze
        s = apply_action(engine, s, ("freeze", None), allow_reuse, rollout_deg=rollout_deg, use_rollout_deg_for_replace=False)
        rollout_prefixes.append([fp.name for fp in s.frozen])

    return s.corr_frozen, s, rollout_prefixes


# ----------------------------- MCTS driver -----------------------------
@torch.no_grad()
def run_mcts(
    engine: DockingEngine,
    policy: ProposalPolicy,
    *,
    n_components: int,
    iters: int,
    c_uct: float,
    allow_reuse: bool,
    rollout_deg: Optional[float],
    rollout_k: int,
    keep_top: int = 20,          # NEW
    progress: bool = True,
    metrics_trace: Optional[List[Dict[str, Any]]] = None,
    metrics_every: int = 1,
) -> Dict[str, Any]:
    import heapq

    root = Node(State(frozen=tuple(), corr_frozen=0.0, current=None))
    t_start = time.time()

    best_reward = -1e18
    best_terminal: Optional[State] = None

    # --- NEW: keep top-N terminal solutions (unique by pose signature) ---
    # signature -> (reward, State)
    top_dict: Dict[Tuple, Tuple[float, State]] = {}
    # min-heap over rewards: (reward, uid, signature)
    top_heap: List[Tuple[float, int, Tuple]] = []
    uid = 0

    def state_signature(st: State) -> Tuple:
        # full pose signature (names + angles + shifts + roll_sign)
        return DockingEngine._frozen_key(st.frozen)

    def push_top(st: State, reward: float) -> None:
        nonlocal uid
        if keep_top <= 0:
            return
        sig = state_signature(st)
        prev = top_dict.get(sig)
        if (prev is not None) and (reward <= prev[0] + 1e-12):
            return  # no improvement for this same solution

        top_dict[sig] = (reward, st)
        uid += 1
        heapq.heappush(top_heap, (reward, uid, sig))

        # prune heap to keep_top (while skipping stale entries)
        while len(top_heap) > keep_top:
            r0, _u0, sig0 = heapq.heappop(top_heap)
            cur = top_dict.get(sig0)
            # if heap entry is stale (not matching best for sig), ignore
            if cur is None:
                continue
            if abs(cur[0] - r0) > 1e-12:
                continue
            # otherwise we removed the current worst valid; drop it from dict
            del top_dict[sig0]

    iterator = range(int(iters))
    if progress and tqdm is not None:
        iterator = tqdm(iterator, total=int(iters), desc="MCTS", dynamic_ncols=True)

    for i in iterator:
        policy.set_iteration(int(i) + 1)
        node = root

        # Selection
        while (not node.is_terminal(n_components)) and node.fully_expanded(engine, policy, n_components, allow_reuse) and node.children:
            node = node.best_child(c_uct)

        # Expansion
        if not node.is_terminal(n_components):
            node = node.expand(engine, policy, n_components, allow_reuse, rollout_deg=rollout_deg)

        # Snapshot the selected/expanded prefix state before rollout fills to terminal.
        prefix_frozen_names = [fp.name for fp in node.state.frozen]
        prefix_corr_frozen = float(node.state.corr_frozen)
        if node.state.current is not None:
            prefix_current_name = node.state.current.name
            prefix_corr_with_current = float(node.state.current.fit.corr)
        else:
            prefix_current_name = None
            prefix_corr_with_current = prefix_corr_frozen
        prefix_components_with_current = (
            prefix_frozen_names + ([prefix_current_name] if prefix_current_name is not None else [])
        )

        # Simulation
        reward, terminal_state, rollout_prefixes = rollout(
            engine, policy, node.state,
            n_components=n_components,
            allow_reuse=allow_reuse,
            rollout_deg=rollout_deg,
            rollout_k=rollout_k,
        )

        # Track best + top-N only for *true terminal* complexes
        is_terminal = (terminal_state.current is None) and (len(terminal_state.frozen) >= n_components)
        if is_terminal:
            policy.observe_terminal_state(terminal_state, float(reward))
            if reward > best_reward:
                best_reward = reward
                best_terminal = terminal_state
            push_top(terminal_state, float(reward))

        # Backprop
        cur = node
        while cur is not None:
            cur.N += 1
            cur.W += float(reward)
            cur = cur.parent

        # show best_reward and current top1 (if exists)
        top1 = max((v[0] for v in top_dict.values()), default=best_reward)
        if tqdm is not None and progress:
            iterator.set_postfix(best=f"{best_reward:.4f}", top1=f"{top1:.4f}", depth=len(terminal_state.frozen))

        if metrics_trace is not None and int(metrics_every) > 0 and ((int(i) + 1) % int(metrics_every) == 0):
            metrics_trace.append({
                "iter": int(i) + 1,
                "elapsed_sec": float(time.time() - t_start),
                "reward": float(reward),
                "is_terminal": bool(is_terminal),
                "terminal_depth": int(len(terminal_state.frozen)),
                "terminal_components": [fp.name for fp in terminal_state.frozen],
                "rollout_prefixes": rollout_prefixes,
                "prefix_frozen_depth": int(len(prefix_frozen_names)),
                "prefix_with_current_depth": int(len(prefix_components_with_current)),
                "prefix_frozen_components": prefix_frozen_names,
                "prefix_current_component": prefix_current_name,
                "prefix_components_with_current": prefix_components_with_current,
                "prefix_corr_frozen": float(prefix_corr_frozen),
                "prefix_corr_with_current": float(prefix_corr_with_current),
                "best_corr_so_far": float(best_reward),
                "top1_corr_so_far": float(top1),
                "best_components_so_far": (
                    [fp.name for fp in best_terminal.frozen]
                    if best_terminal is not None else []
                ),
            })

    # Build sorted top list
    top_states = sorted((v for v in top_dict.values()), key=lambda x: x[0], reverse=True)
    top_states = [st for (_r, st) in top_states]

    # Ensure best_terminal matches top1 if available
    if top_states:
        best_terminal = top_states[0]
        best_reward = best_terminal.corr_frozen

    result = {
        "best_reward": float(best_reward),
        "best_state": best_terminal,
        "top_states": top_states,     # NEW
        "root_visits": int(root.N),
    }
    return result



@torch.no_grad()
def dock_manual_set(
    engine: DockingEngine,
    names: List[str],
    *,
    permute: bool = True,
    max_perms: int = 720,   # safety cap (6! = 720). For >6 proteins, don't permute by default.
    allow_reuse: bool = False,
) -> State:
    """
    Dock a fixed set of proteins into the map using the same sequential docking logic:
      dock vs frozen -> freeze -> repeat.

    If permute=True, tries all permutations up to max_perms and returns the best final state.
    """
    if len(names) == 0:
        return State(frozen=tuple(), corr_frozen=0.0, current=None)

    # If duplicates exist, force allow_reuse behavior for manual docking
    if len(set(names)) != len(names):
        allow_reuse = True

    orders: List[Tuple[str, ...]]
    if permute and len(names) <= 6:
        orders = list(itertools.permutations(names))
        if len(orders) > max_perms:
            orders = orders[:max_perms]
    else:
        orders = [tuple(names)]

    best_state: Optional[State] = None
    best_corr = -1e18

    for order in orders:
        frozen: Tuple[FrozenPlacement, ...] = tuple()
        corr_frozen = 0.0

        for nm in order:
            # respect reuse rule
            if (not allow_reuse) and any(fp.name == nm for fp in frozen):
                corr_frozen = -1e18
                break

            fit = engine.dock_candidate(frozen, nm)
            cur = CurrentPlacement(name=nm, fit=fit)
            frozen, corr_frozen = engine.freeze_current(frozen, cur)

        st = State(frozen=frozen, corr_frozen=float(corr_frozen), current=None)
        if st.corr_frozen > best_corr:
            best_corr = st.corr_frozen
            best_state = st

    assert best_state is not None
    return best_state

# ----------------------------- IO helpers -----------------------------
def euler_zyz_matrix_np(psi: float, theta: float, phi: float) -> np.ndarray:
    c1, s1 = math.cos(psi), math.sin(psi)
    c2, s2 = math.cos(theta), math.sin(theta)
    c3, s3 = math.cos(phi), math.sin(phi)

    Rz1 = np.array([[c1, -s1, 0.0],
                    [s1,  c1, 0.0],
                    [0.0, 0.0, 1.0]], dtype=np.float32)
    Ry  = np.array([[ c2, 0.0, s2],
                    [0.0, 1.0, 0.0],
                    [-s2, 0.0, c2]], dtype=np.float32)
    Rz2 = np.array([[c3, -s3, 0.0],
                    [s3,  c3, 0.0],
                    [0.0, 0.0, 1.0]], dtype=np.float32)
    return Rz1 @ Ry @ Rz2


def write_joint_pdb(
    state: State,
    db: ProteinDB,
    em_map,
    out_path: str,
    tag = None
) -> None:
    """
    Write a combined PDB for all frozen placements in `state`.

    For each FrozenPlacement:
      - take original PDB coords from the DB,
      - center them (same as docking),
      - rotate by the Euler angles in fp.fit.euler_rad,
      - translate into map coordinates:

          coords_out = (coords - centroid) @ R^T
                       + map_origin + map_center
                       + roll_sign * shift_ang

      - assign a unique chain ID (A, B, C, ...).
    """
    # some sugar on out_path
    if tag is not None:
        if str(out_path).endswith('.pdb'):
            _pth = Path(out_path)
            out_path = _pth.parent / f'{_pth.stem}_{tag}.pdb'
        else:
            # assume this is a directory
            Path(out_path).mkdir(exist_ok=True, parents=True)
            out_path = Path(out_path) / f'{tag}.pdb'

    # chain IDs we'll use for each component
    chain_ids = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    if len(state.frozen) > len(chain_ids):
        raise ValueError("Too many components for available chain IDs in this simple writer.")

    # map geometry
    dx, dy, dz = em_map.voxel
    try:
        xorg, yorg, zorg = em_map.origin
    except Exception:
        xorg, yorg, zorg = 0.0, 0.0, 0.0

    nz, ny, nx = em_map.data.shape
    center = np.array([(nx - 1) * dx / 2.0,
                       (ny - 1) * dy / 2.0,
                       (nz - 1) * dz / 2.0], dtype=np.float32)
    origin = np.array([xorg, yorg, zorg], dtype=np.float32)

    atom_serial = 1

    with open(out_path, "w") as out:
        out.write("REMARK Joint PDB written by cryosearch.mcts_dock\n")
        out.write(f"REMARK Final corr_total: {state.corr_frozen:.6f}\n")
        out.write(f"REMARK Components: {len(state.frozen)}\n")

        for i, fp in enumerate(state.frozen):
            name = fp.name
            chain_id = chain_ids[i]

            pdb_path = db.name_to_path[name]
            # original coords for this protein
            coords_np = db.coords(name)      # (N,3), same coords used for docking
            if coords_np.shape[0] == 0:
                continue
            cen = coords_np.mean(axis=0, keepdims=True)   # (1,3)

            # rotation matrix
            psi, theta, phi = fp.fit.euler_rad
            R = euler_zyz_matrix_np(float(psi), float(theta), float(phi))    # (3,3)

            # translation in Å: origin + center + roll_sign * shift_ang
            shift_ang = np.array(fp.fit.shift_ang, dtype=np.float32)         # (3,)
            t = origin + center + float(fp.roll_sign) * shift_ang            # (3,)

            out.write(f"REMARK Component {i+1}: {name}\n")

            # now walk the original PDB and rewrite only ATOM/HETATM records
            with open(pdb_path, "r") as fh:
                lines = fh.readlines()

            coord_idx = 0  # index into coords_np
            for line in lines:
                rec = line[:6]
                if rec.startswith("ATOM") or rec.startswith("HETATM"):
                    if coord_idx >= coords_np.shape[0]:
                        # safety: in case of mismatch, skip extra atoms
                        continue

                    x0, y0, z0 = coords_np[coord_idx]
                    coord_idx += 1

                    # transform
                    v = np.array([x0, y0, z0], dtype=np.float32)[None, :]       # (1,3)
                    v = (v - cen) @ R.T + t[None, :]
                    x2, y2, z2 = float(v[0, 0]), float(v[0, 1]), float(v[0, 2])

                    # build a new PDB line:
                    # columns:  0-5  "ATOM  "
                    #           6-10 serial
                    #           11    ' '
                    #           12-15 atom name
                    #           16    altLoc
                    #           17-19 resName
                    #           20    ' '
                    #           21    chainID
                    #           22-25 resSeq
                    #           26    iCode
                    #           30-37 x, 38-45 y, 46-53 z
                    # we reuse most of the residue/atom fields from the original line

                    line = line.rstrip("\n").ljust(80)
                    new_line = (
                        f"{line[0:6]}"                       # "ATOM  "
                        f"{atom_serial:5d}"                  # serial
                        f"{line[11:21]}"                     # atom name, altLoc, resName, ' '
                        f"{chain_id}"                        # new chainID
                        f"{line[22:26]}"                     # resSeq + iCode
                        f"   "                              # 27-29 (blank)
                        f"{x2:8.3f}{y2:8.3f}{z2:8.3f}"       # xyz
                        f"{line[54:80]}"                     # rest (occupancy, tempFactor, element, charge)
                    )
                    out.write(new_line.rstrip() + "\n")
                    atom_serial += 1
                else:
                    # skip non-atom records except maybe MODEL/ENDMDL etc.
                    # (you can keep them if you want, but they tend to clutter)
                    continue

            out.write("TER\n")

        out.write("END\n")

    print(f"[write_joint_pdb] Wrote joint PDB with {len(state.frozen)} components to: {out_path}")

def canon_name(s: str) -> str:
    return Path(s).stem

def load_graph(path: str) -> Dict[str, List[Tuple[float, str]]]:
    with open(path, "r") as f:
        g = json.load(f)

    out: Dict[str, List[Tuple[float, str]]] = {}
    for k, vs in g.items():
        kk = canon_name(k)
        edges: List[Tuple[float, str]] = []
        if isinstance(vs, list):
            for item in vs:
                # weighted edge: [tm, protein]
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    tm, nb = item
                    try:
                        w = float(tm)
                    except Exception:
                        w = 1.0
                    edges.append((w, canon_name(nb)))
                else:
                    # unweighted edge: "protein"
                    edges.append((1.0, canon_name(item)))
        out[kk] = edges
    return out


def load_database(db_path: str, max_proteins: Optional[int] = None) -> Dict[str, str]:
    p = Path(db_path)
    paths: List[str] = []
    if p.is_dir():
        paths = [str(x) for x in sorted(p.rglob("*.pdb"))]
    else:
        # treat as text file
        with open(db_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                paths.append(line)

    if max_proteins is not None:
        paths = paths[: int(max_proteins)]

    name_to_path: Dict[str, str] = {}
    for x in paths:
        name = canon_name(x)
        # avoid collisions
        if name in name_to_path:
            # disambiguate with suffix
            base = name
            j = 2
            while f"{base}__{j}" in name_to_path:
                j += 1
            name = f"{base}__{j}"
        name_to_path[name] = x
    return name_to_path
def print_top_solutions(top_states: List[State], max_show: int = 30) -> None:
    print("\n=== Top solutions (terminal states) ===")
    for r, st in enumerate(top_states[:max_show], start=1):
        names = [fp.name for fp in st.frozen]
        print(f"{r:02d}. corr={st.corr_frozen:.6f}  components={len(st.frozen)}  "
              f"{' + '.join(names)}")


def print_solution(best_state: State):
    print("\n=== Best complex ===")
    print(f"Final corr_total: {best_state.corr_frozen:.6f}")
    print(f"Components: {len(best_state.frozen)}")
    for i, fp in enumerate(best_state.frozen, start=1):
        psi, th, ph = [math.degrees(x) for x in fp.fit.euler_rad]
        print(f"[{i:02d}] {fp.name}")
        print(f"     corr_total(pred at dock time): {fp.fit.corr:.6f}")
        print(f"     euler(deg)  psi={psi:7.2f} theta={th:7.2f} phi={ph:7.2f}")
        print(f"     shift_vox   {fp.fit.shift_vox}  roll_sign={fp.roll_sign:+d}")
        print(f"     shift_ang   {fp.fit.shift_ang}")


# ----------------------------- Main -----------------------------

def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser("MCTS multimer docking (freeze/replace)")

    ap.add_argument("mrc", help="Input MRC map")
    ap.add_argument("--db", required=True, help="Protein database: directory of PDBs OR text file listing PDB paths")
    ap.add_argument("--n-components", type=int, required=True, help="Number of components in complex")

    graph_inputs = ap.add_mutually_exclusive_group()
    graph_inputs.add_argument(
        "--graph",
        type=str,
        default=None,
        help="Optional JSON: {protein:[neighbors,...]} by structural similarity",
    )
    graph_inputs.add_argument(
        "--foldseek-search",
        type=str,
        default=None,
        help="Foldseek/custom pairwise TSV used as a weighted proposal graph.",
    )
    graph_inputs.add_argument(
        "--foldseek-clusters",
        type=str,
        default=None,
        help="Foldseek two-column representative/member cluster TSV.",
    )
    ap.add_argument("--max-proteins", type=int, default=None, help="Limit number of proteins loaded from DB (debug)")

    # docking params
    ap.add_argument("-res", type=float, default=12.0)
    ap.add_argument("-cutoff", type=float, default=0.04)
    ap.add_argument("--corr-mode", type=int, choices=[0, 1], default=1)
    ap.add_argument("--deg-fine", type=float, default=20.0)
    ap.add_argument("--deg-coarse", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda:0")

    # clash / overlap prevention
    ap.add_argument("--clash-hard", action="store_true", help="Hard forbid strong overlap with frozen complex")
    ap.add_argument("--clash-thresh", type=float, default=0.85)
    ap.add_argument("--clash-weight", type=float, default=0.0, help="Soft penalty weight (if not hard)")
    ap.add_argument("--clash-power", type=float, default=2.0)

    # steric (excluded-volume) clash prevention
    ap.add_argument("--steric-radius", type=float, default=2.0,
                    help="Excluded-volume radius in Å used for steric masking (enabled by --clash-hard unless --steric-off).")
    ap.add_argument("--steric-eps", type=float, default=1e-3,
                    help="Forbidden-overlap threshold for declaring a steric clash (smaller is stricter).")
    ap.add_argument("--steric-weight", type=float, default=0.0,
                    help="Soft steric penalty weight. If >0, docking score is adjusted by subtracting: "
                         "steric_weight * relu(clash_frac - steric_thresh)**steric_power, where clash_frac is a "
                         "normalized steric overlap measure.")
    ap.add_argument("--steric-thresh", type=float, default=0.0,
                    help="Allowed normalized steric overlap before the soft penalty activates (default: 0.0).")
    ap.add_argument("--steric-power", type=float, default=1.0,
                    help="Exponent for the soft steric penalty (default: 1.0).")
    ap.add_argument("--steric-soft-only", action="store_true",
                    help="Disable hard steric masking but still compute/apply soft steric penalty if --steric-weight > 0.")
    ap.add_argument("--steric-off", action="store_true",
                    help="Disable steric masking even if --clash-hard is set.")

    # MCTS params
    ap.add_argument("--iters", type=int, default=50, help="Number of MCTS simulations")
    ap.add_argument("--c-uct", type=float, default=1.5, help="UCT exploration constant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-reuse", action="store_true", help="Allow reusing same protein multiple times (homomers)")

    # action proposal sizes
    ap.add_argument("--init-k", type=int, default=16, help="How many proteins to propose when choosing a new slot")
    ap.add_argument("--replace-k", type=int, default=16, help="How many replacements to propose when current exists")

    # rollout params
    ap.add_argument("--rollout-deg", type=float, default=None, help="Use coarser deg_fine for rollout (speed)")
    ap.add_argument("--rollout-k", type=int, default=1, help="Best-of-k candidates during rollout per component")

    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--keep-top", type=int, default=30,
                help="Keep and print the top-N terminal solutions found during MCTS (default: 30)")
    ap.add_argument("--tm-power", type=float, default=1.0,
                    help="Graph neighbor sampling weight uses score^tm_power (default: 1.0)")

    # Foldseek graph inputs. The format must match Foldseek --format-output.
    ap.add_argument(
        "--foldseek-format",
        type=str,
        default="query,target,qtmscore,ttmscore",
        help="Comma-separated columns in --foldseek-search (default: "
             "query,target,qtmscore,ttmscore).",
    )
    ap.add_argument(
        "--foldseek-score",
        type=str,
        default="min-tm",
        help="Edge score: min-tm, mean-tm, max-tm, or a numeric column named in "
             "--foldseek-format (default: min-tm).",
    )
    ap.add_argument(
        "--foldseek-score-scale",
        type=float,
        default=1.0,
        help="Multiply parsed Foldseek scores by this value before filtering.",
    )
    ap.add_argument(
        "--foldseek-min-score",
        type=float,
        default=0.0,
        help="Discard Foldseek search edges below this score after scaling.",
    )
    ap.add_argument(
        "--foldseek-max-neighbors",
        type=int,
        default=0,
        help="Keep at most this many highest-scoring search neighbors per protein; "
             "0 keeps all.",
    )
    ap.add_argument(
        "--foldseek-directed",
        action="store_true",
        help="Keep search edges directed. By default every Foldseek hit is made reciprocal.",
    )
    ap.add_argument(
        "--foldseek-cluster-weight",
        type=float,
        default=1.0,
        help="Proposal weight between members of the same Foldseek cluster.",
    )

    # io
    ap.add_argument(
        "--manual-proteins",
        type=str,
        default=None,
        help="Comma/space-separated list of proteins to dock in a fixed set "
            "(e.g. 'Q8CDR2,Q9D9V4,Q8VIG3'). If set, runs manual eval instead of MCTS."
    )
    ap.add_argument(
        "--manual-permute",
        action="store_true",
        help="For --manual-proteins, try all permutations (up to 6 proteins) and keep best."
    )
    ap.add_argument(
        "--out-joint-pdb",
        type=str,
        default=None,
        help="If set, save a joint PDB for the best solution (manual or MCTS)."
    )

    graph_bias = ap.add_mutually_exclusive_group()
    graph_bias.add_argument(
        "--graph-strength",
        type=float,
        default=None,
        help="Continuous similarity-graph bias in [0, 1]: 0 samples uniformly and "
             "1 always proposes graph neighbors when available (default: 0.95).",
    )
    graph_bias.add_argument(
        "--graph-eps",
        type=float,
        default=None,
        help="Legacy inverse of --graph-strength: probability of ignoring the graph "
             "and sampling uniformly (default: 0.05).",
    )

    # Proposal seeds are useful with either a Foldseek graph or embedding bias.
    ap.add_argument(
        "--proposal-seed-top-monomer",
        action="store_true",
        help="Use the best Stage-0 monomer as a proposal seed.",
    )
    ap.add_argument(
        "--proposal-seed-protein",
        type=str,
        default=None,
        help="Explicit protein name (or unique suffix) to use as a proposal seed.",
    )
    ap.add_argument(
        "--proposal-seed-first",
        action="store_true",
        help="Force the first component proposal to begin with the first available seed.",
    )

    # embedding-based dynamic similarity bias (from apt embeddings branch)
    ap.add_argument(
        "--similarity-mode",
        type=str,
        choices=["off", "more", "less"],
        default="off",
        help="Dynamic embedding similarity bias mode: 'more' favors proteins above "
             "--similarity-threshold, 'less' favors proteins below it.",
    )
    ap.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.7,
        help="Cosine-similarity threshold used by --similarity-mode.",
    )
    ap.add_argument(
        "--similarity-weight",
        type=float,
        default=5.0,
        help="Strength of similarity bias. Candidate weights are multiplied by "
             "1 + similarity_weight * delta**similarity-power.",
    )
    ap.add_argument(
        "--similarity-power",
        type=float,
        default=1.0,
        help="Exponent on similarity delta from threshold.",
    )
    ap.add_argument(
        "--similarity-eps",
        type=float,
        default=0.0,
        help="Probability of ignoring embedding similarity bias for a proposal step.",
    )
    ap.add_argument(
        "--similarity-warmup-iters",
        type=int,
        default=0,
        help="Run this many initial MCTS iterations without embedding similarity bias.",
    )
    ap.add_argument(
        "--similarity-anchor-source",
        type=str,
        choices=["current", "history", "hybrid", "seed"],
        default="current",
        help="Anchors for embedding bias: current frozen proteins, top-reward history, "
             "both, or fixed seed anchors.",
    )
    ap.add_argument(
        "--similarity-history-topk",
        type=int,
        default=32,
        help="Number of best terminal complexes to mine for anchor proteins when "
             "--similarity-anchor-source uses history or hybrid.",
    )
    ap.add_argument(
        "--similarity-seed-top-monomer",
        action="store_true",
        help="Use Stage-0 top monomer as a fixed APT seed anchor.",
    )
    ap.add_argument(
        "--similarity-seed-protein",
        type=str,
        default=None,
        help="Optional explicit protein name (or unique suffix) to use as an APT seed anchor.",
    )
    ap.add_argument(
        "--similarity-order-mode",
        type=str,
        choices=["weighted", "ranked"],
        default="weighted",
        help="How to choose candidates after similarity weighting: random weighted sample "
             "or deterministic rank by score.",
    )
    ap.add_argument(
        "--similarity-seed-first",
        action="store_true",
        help="When seed anchors are set, force the first component proposal to start with "
             "the first available seed protein.",
    )
    ap.add_argument(
        "--similarity-ntoks",
        type=int,
        default=32,
        help="APT embedding token count (embedding dim = ntoks * n_levels).",
    )
    ap.add_argument(
        "--similarity-max-points",
        type=int,
        default=256,
        help="Maximum number of input points per protein for APT embedding "
             "(uniform downsample if longer).",
    )
    ap.add_argument(
        "--similarity-device",
        type=str,
        default="cpu",
        help="Device for APT embedding generation (default: cpu).",
    )
    ap.add_argument(
        "--similarity-metric",
        type=str,
        choices=["cosine"],
        default="cosine",
        help="Vector DB metric used for similarity scoring.",
    )
    ap.add_argument(
        "--similarity-apt-path",
        type=str,
        default=None,
        help="Optional path to cloned apt embeddings repo root (contains apt/). "
             "Used as a fallback if importing installed apt fails.",
    )
    ap.add_argument(
        "--similarity-tokenizer-ckpt",
        type=str,
        default=None,
        help="Optional path to APT tokenizer checkpoint (tokenizer128.pt).",
    )

    ap.add_argument(
        "--refine-top",
        type=int,
        default=0,
        help="If >0, run a second MCTS restricted to the proteins appearing in the "
            "top-N complexes from the first run (default: 0, disabled).",
    )
    ap.add_argument(
        "--refine-iters",
        type=int,
        default=None,
        help="Number of MCTS iterations for the refinement stage. "
            "If None, reuse --iters from the first stage.",
    )

    ap.add_argument(
        "--monomer-cache",
        type=str,
        default=None,
        help="Optional JSON file storing cached monomer screen scores. "
            "If not set and --monomer-screen is used, defaults to <mrc_basename>_monomers.json.",
    )


    ap.add_argument(
        "--monomer-screen",
        action="store_true",
        help="First dock every protein individually as a monomer, keep the top-N "
            "proteins by monomer correlation, then run MCTS restricted to that subset.",
    )
    ap.add_argument(
        "--monomer-top",
        type=int,
        default=50,
        help="Number of best monomers to keep when using --monomer-screen (default: 50).",
    )
    ap.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        help="If set, write MCTS trajectory + final selected proteins to this JSON path.",
    )
    ap.add_argument(
        "--metrics-every",
        type=int,
        default=1,
        help="Record one trajectory point every N MCTS iterations in --metrics-json.",
    )






    args = ap.parse_args(argv)

    try:
        args.graph_strength, args.graph_eps = resolve_graph_bias(
            args.graph_strength, args.graph_eps
        )
    except ValueError as exc:
        ap.error(str(exc))

    dev = torch.device(args.device if (torch.cuda.is_available() and "cuda" in args.device) else "cpu")
    torch.set_grad_enabled(False)

    rng = random.Random(int(args.seed))

    print(f"Map: {args.mrc}")
    print(f"DB:  {args.db}")
    print(f"n_components={args.n_components}  iters={args.iters}  device={dev}")

    # load db
    name_to_path = load_database(args.db, max_proteins=args.max_proteins)
    if not name_to_path:
        raise RuntimeError("Database is empty (no pdbs found).")

    # Load an optional proposal graph. Foldseek clustering is represented as an
    # implicit clique to avoid quadratic storage for large clusters.
    graph_full: Optional[Any] = None
    graph_source = "none"
    graph_metadata: Dict[str, Any] = {
        "type": "none",
        "strength": float(args.graph_strength),
        "uniform_probability": float(args.graph_eps),
    }
    if args.graph is not None:
        graph_full = load_graph(args.graph)
        graph_source = f"JSON graph {args.graph}"
        graph_metadata = {
            "type": "json",
            "path": args.graph,
            "strength": float(args.graph_strength),
            "uniform_probability": float(args.graph_eps),
        }
    elif args.foldseek_search is not None:
        graph_full, foldseek_stats = load_foldseek_search_graph(
            args.foldseek_search,
            columns=args.foldseek_format,
            score=args.foldseek_score,
            score_scale=args.foldseek_score_scale,
            min_score=args.foldseek_min_score,
            max_neighbors=args.foldseek_max_neighbors,
            directed=bool(args.foldseek_directed),
        )
        graph_source = f"Foldseek search {args.foldseek_search}"
        graph_metadata = {
            "type": "foldseek_search",
            "path": args.foldseek_search,
            "format": args.foldseek_format,
            "score": args.foldseek_score,
            "score_scale": float(args.foldseek_score_scale),
            "min_score": float(args.foldseek_min_score),
            "max_neighbors": int(args.foldseek_max_neighbors),
            "directed": bool(args.foldseek_directed),
            "strength": float(args.graph_strength),
            "uniform_probability": float(args.graph_eps),
            "rows_read": int(foldseek_stats.rows_read),
            "rows_kept": int(foldseek_stats.rows_kept),
        }
        print(
            "[Foldseek] Search graph: "
            f"rows={foldseek_stats.rows_read}, kept={foldseek_stats.rows_kept}, "
            f"below_threshold={foldseek_stats.rows_below_threshold}, "
            f"self_hits={foldseek_stats.self_hits_skipped}, "
            f"nodes={foldseek_stats.node_count}, edges={foldseek_stats.edge_count}"
        )
    elif args.foldseek_clusters is not None:
        graph_full = load_foldseek_cluster_graph(
            args.foldseek_clusters,
            weight=args.foldseek_cluster_weight,
        )
        graph_source = f"Foldseek clusters {args.foldseek_clusters}"
        graph_metadata = {
            "type": "foldseek_clusters",
            "path": args.foldseek_clusters,
            "weight": float(args.foldseek_cluster_weight),
            "strength": float(args.graph_strength),
            "uniform_probability": float(args.graph_eps),
            "clusters": int(graph_full.cluster_count),
            "nodes": int(graph_full.node_count),
            "implicit_directed_edges": int(graph_full.edge_count),
        }
        print(
            "[Foldseek] Cluster graph: "
            f"clusters={graph_full.cluster_count}, nodes={graph_full.node_count}, "
            f"implicit_edges={graph_full.edge_count}, weight={graph_full.weight:.4g}"
        )

    if graph_full is not None:
        graph_full = filter_graph_for_names(graph_full, list(name_to_path.keys()))
        if isinstance(graph_full, FoldseekClusterGraph):
            matched_nodes = graph_full.node_count
            matched_edges = graph_full.edge_count
        else:
            matched_nodes = len(graph_full)
            matched_edges = sum(len(neighbors) for neighbors in graph_full.values())
        graph_metadata["matched_nodes"] = int(matched_nodes)
        graph_metadata["matched_directed_edges"] = int(matched_edges)
        print(
            f"[Graph] Loaded {graph_source}; {matched_nodes} source proteins "
            f"and {matched_edges} directed edges match the docking database."
        )
        print(
            f"[Graph] Proposal strength={args.graph_strength:.3f} "
            f"(uniform probability={args.graph_eps:.3f})."
        )
        if matched_nodes == 0:
            raise ValueError(
                "The proposal graph has no protein identifiers matching the docking database. "
                "Check Foldseek input filenames and CryoSearch DB names."
            )
        if matched_edges == 0:
            print(
                "[Graph] Warning: the matched graph contains no usable neighbor edges; "
                "proposals will fall back to uniform sampling."
            )

    db = ProteinDB(name_to_path, dev)
    



    em_map = read_mrc(args.mrc)

    # ---- steric configuration ----
    # steric_off disables *all* steric terms (hard and soft).
    steric_weight = float(args.steric_weight)
    steric_thresh = float(args.steric_thresh)
    steric_power = float(args.steric_power)
    if bool(args.steric_off):
        steric_weight = 0.0

    # By default, steric hard-masking is tied to --clash-hard, but can be disabled
    # while keeping the soft penalty via --steric-soft-only.
    steric_hard = bool(args.clash_hard) and (not bool(args.steric_off)) and (not bool(args.steric_soft_only))

    engine = DockingEngine(
        em_map,
        db,
        res=args.res,
        cutoff=args.cutoff,
        corr_mode=args.corr_mode,
        deg_fine=args.deg_fine,
        deg_coarse=args.deg_coarse,
        top_k=args.top_k,
        batch_size=args.batch_size,
        clash_hard=args.clash_hard,
        clash_thresh=args.clash_thresh,
        clash_weight=args.clash_weight,
        clash_power=args.clash_power,
        steric_hard=steric_hard,
        steric_radius=args.steric_radius,
        steric_eps=args.steric_eps,
        steric_weight=steric_weight,
        steric_thresh=steric_thresh,
        steric_power=steric_power,
        p0_cache_size=16,
        dock_cache_size=4096,
    )

    # ---- Manual evaluation utility ----
    if args.manual_proteins is not None:
        tokens = parse_manual_list(args.manual_proteins)
        db_names = db.names()
        resolved = [resolve_db_name(t, db_names) for t in tokens]

        print("\n[manual] proteins:", resolved)
        st = dock_manual_set(
            engine,
            resolved,
            permute=bool(args.manual_permute),
            allow_reuse=bool(args.allow_reuse),
        )
        print_solution(st)

        if args.out_joint_pdb:
            write_joint_pdb(st, db, em_map, args.out_joint_pdb)

        return
    # ---------- Stage 0: optional monomer screen ----------
    # ---------- Stage 0: optional monomer screen (with cache) ----------
    all_db_names = db.names()

    if args.monomer_screen:
        # Decide cache file
        if args.monomer_cache:
            cache_path = args.monomer_cache
        else:
            base = os.path.splitext(os.path.basename(args.mrc))[0]
            cache_path = base + "_monomers.json"

        print("\n[Stage 0] Exhaustive monomer screen over full database "
            f"(cache: {cache_path})")

        # You can choose to use args.deg_fine or a separate value as the screen resolution.
        # Here we use None to let the engine's default angular step apply;
        # if you prefer, replace 'None' with args.deg_fine.
        deg_screen = None

        monomer_results = screen_monomers_with_cache(
            engine,
            em_map=em_map,
            db=db,
            mrc_path=args.mrc,
            res=args.res,
            cutoff=args.cutoff,
            corr_mode=args.corr_mode,
            deg_screen=deg_screen,
            cache_path=cache_path,
            progress=(not args.no_progress),
        )

        top_n = min(args.monomer_top, len(monomer_results))
        print(f"[Stage 0] Keeping top {top_n} proteins out of {len(monomer_results)}")

        for i, (corr, name, _fit) in enumerate(monomer_results[:top_n], start=1):
            print(f"  {i:3d}. {name:30s}  corr={corr:.4f}")

        allowed_names_stage1 = [name for (corr, name, _fit) in monomer_results[:top_n]]
        # Show exactly which monomers will be used and where they come from.
        print("\n[Stage 0] Using monomers for Stage 1:")
        for nm in allowed_names_stage1:
            path = db.name_to_path.get(nm, "<unknown>")
            print(f"  - {nm}  ->  {path}")
    else:
        allowed_names_stage1 = all_db_names

    similarity_seed_anchors_stage1: List[str] = []
    seed_top_monomer = bool(
        args.proposal_seed_top_monomer or args.similarity_seed_top_monomer
    )
    seed_first = bool(args.proposal_seed_first or args.similarity_seed_first)
    if seed_top_monomer:
        if not args.monomer_screen:
            raise ValueError(
                "--proposal-seed-top-monomer requires --monomer-screen "
                "so the top monomer can be identified."
            )
        if not allowed_names_stage1:
            raise ValueError("No proteins available for Stage 1; cannot select seed monomer.")
        similarity_seed_anchors_stage1.append(str(allowed_names_stage1[0]))
    explicit_seed = args.proposal_seed_protein or args.similarity_seed_protein
    if explicit_seed:
        similarity_seed_anchors_stage1.insert(
            0, resolve_db_name(explicit_seed, allowed_names_stage1)
        )
    similarity_seed_anchors_stage1 = list(dict.fromkeys(similarity_seed_anchors_stage1))

    similarity_index_stage1: Optional[EmbeddingSimilarityIndex] = None
    if args.similarity_mode != "off":
        print(
            "\n[Similarity] Building APT embedding index for Stage 1 "
            f"({len(allowed_names_stage1)} proteins, mode={args.similarity_mode}, "
            f"threshold={args.similarity_threshold:.3f})"
        )
        similarity_index_stage1, skipped_sim = build_embedding_similarity_index(
            db,
            allowed_names_stage1,
            apt_repo_path=args.similarity_apt_path,
            tokenizer_ckpt=args.similarity_tokenizer_ckpt,
            embedding_device=args.similarity_device,
            ntoks=args.similarity_ntoks,
            max_points=args.similarity_max_points,
            metric=args.similarity_metric,
            progress=(not args.no_progress),
        )
        print(
            f"[Similarity] Indexed {len(similarity_index_stage1.names)} proteins "
            f"(skipped {len(skipped_sim)})."
        )
        print(
            "[Similarity] Runtime bias policy: "
            f"warmup_iters={int(args.similarity_warmup_iters)}, "
            f"anchor_source={args.similarity_anchor_source}, "
            f"history_topk={int(args.similarity_history_topk)}, "
            f"order_mode={args.similarity_order_mode}, "
            f"seed_first={seed_first}"
        )
        if similarity_seed_anchors_stage1:
            print(
                "[Similarity] Seed anchors: "
                + ", ".join(similarity_seed_anchors_stage1)
            )
        if skipped_sim:
            print(f"[Similarity] First skipped examples: {', '.join(skipped_sim[:10])}")

    graph_stage1 = filter_graph_for_names(graph_full, allowed_names_stage1)

    policy_stage1 = ProposalPolicy(
        all_names=allowed_names_stage1,
        graph=graph_stage1,
        similarity_index=similarity_index_stage1,
        rng=rng,
        init_k=args.init_k,
        replace_k=args.replace_k,
        tm_power=args.tm_power,
        graph_eps=args.graph_eps,
        similarity_mode=args.similarity_mode,
        similarity_threshold=args.similarity_threshold,
        similarity_weight=args.similarity_weight,
        similarity_power=args.similarity_power,
        similarity_eps=args.similarity_eps,
        similarity_warmup_iters=args.similarity_warmup_iters,
        similarity_anchor_source=args.similarity_anchor_source,
        similarity_history_topk=args.similarity_history_topk,
        similarity_seed_anchors=similarity_seed_anchors_stage1,
        similarity_order_mode=args.similarity_order_mode,
        similarity_seed_first=seed_first,
    )



    t0 = time.time()
    stage1_metrics: List[Dict[str, Any]] = []
    
    print("\n[Stage 1] Running MCTS on restricted set of proteins")
    out = run_mcts(
        engine,
        policy_stage1,
        n_components=int(args.n_components),
        iters=int(args.iters),
        c_uct=float(args.c_uct),
        allow_reuse=bool(args.allow_reuse),
        rollout_deg=(float(args.rollout_deg) if args.rollout_deg is not None else None),
        rollout_k=int(args.rollout_k),
        keep_top=int(args.keep_top),
        progress=(not args.no_progress),
        metrics_trace=stage1_metrics,
        metrics_every=max(1, int(args.metrics_every)),
    )

    best_state: State = out["best_state"]
    top_states: List[State] = out.get("top_states", [])
    t1 = time.time()
    print("\n=== Stage 1 results ===")
    print_solution(best_state)
    print_top_solutions(top_states, max_show=args.keep_top)

    if args.out_joint_pdb and best_state is not None and not args.refine_top:
        # If we are not doing a separate refinement, write Stage 1 best as final

        for i in range(len(top_states)):
            write_joint_pdb(top_states[i], db, em_map, args.out_joint_pdb, tag=f"{i:0{2}d}")




    print(f"\nTime: {t1 - t0:.2f} s  (root_visits={out['root_visits']})")
    # ---------- Stage 2: optional refinement over top-K complexes ----------
    stage2_metrics: List[Dict[str, Any]] = []
    out_ref = None
    best_state_ref: Optional[State] = None
    top_states_ref: List[State] = []
    if args.refine_top and args.refine_top > 0 and top_states:
        k = min(args.refine_top, len(top_states))
        selected_states = top_states[:k]

        refine_allowed_names = sorted({fp.name for st in selected_states for fp in st.frozen})
        print("\n[Stage 2] Refinement: restricting to proteins from top-K Stage 1 complexes:")
        for nm in refine_allowed_names:
            print(f"  - {nm}")

        if len(refine_allowed_names) == 0:
            print("[Stage 2] No proteins found in top states, skipping refinement.")
        else:
            graph_ref = filter_graph_for_names(graph_full, refine_allowed_names)

            policy_ref = ProposalPolicy(
                all_names=refine_allowed_names,
                graph=graph_ref,
                similarity_index=similarity_index_stage1,
                rng=rng,
                init_k=args.init_k,
                replace_k=args.replace_k,
                tm_power=args.tm_power,
                graph_eps=args.graph_eps,
                similarity_mode=args.similarity_mode,
                similarity_threshold=args.similarity_threshold,
                similarity_weight=args.similarity_weight,
                similarity_power=args.similarity_power,
                similarity_eps=args.similarity_eps,
                similarity_warmup_iters=args.similarity_warmup_iters,
                similarity_anchor_source=args.similarity_anchor_source,
                similarity_history_topk=args.similarity_history_topk,
                similarity_seed_anchors=similarity_seed_anchors_stage1,
                similarity_order_mode=args.similarity_order_mode,
                similarity_seed_first=seed_first,
            )

            refine_iters = args.refine_iters if args.refine_iters is not None else args.iters
            print(f"\n[Stage 2] Running refinement MCTS with {refine_iters} iterations")
            out_ref = run_mcts(
                engine,
                policy_ref,
                n_components=int(args.n_components),
                iters=int(refine_iters),
                c_uct=float(args.c_uct),
                allow_reuse=bool(args.allow_reuse),
                rollout_deg=(float(args.rollout_deg) if args.rollout_deg is not None else None),
                rollout_k=int(args.rollout_k),
                keep_top=int(args.keep_top),
                progress=(not args.no_progress),
                metrics_trace=stage2_metrics,
                metrics_every=max(1, int(args.metrics_every)),
            )

            best_state_ref = out_ref["best_state"]
            top_states_ref = out_ref.get("top_states", [])

            print("\n=== Stage 2 (refinement) results ===")
            print_solution(best_state_ref)
            print_top_solutions(top_states_ref, max_show=args.keep_top)

            if args.out_joint_pdb and best_state_ref is not None:
                # final PDB is from refinement stage
                write_joint_pdb(best_state_ref, db, em_map, args.out_joint_pdb)

    if args.metrics_json:
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        final_state = best_state_ref if best_state_ref is not None else best_state
        payload: Dict[str, Any] = {
            "map_mrc": args.mrc,
            "db": args.db,
            "n_components": int(args.n_components),
            "allow_reuse": bool(args.allow_reuse),
            "similarity_mode": str(args.similarity_mode),
            "proposal_graph": graph_metadata,
            "stage1": {
                "root_visits": int(out["root_visits"]),
                "best_corr": float(out["best_reward"]),
                "best_components": [fp.name for fp in best_state.frozen] if best_state is not None else [],
                "trajectory": stage1_metrics,
            },
            "final": {
                "best_corr": float(final_state.corr_frozen) if final_state is not None else None,
                "selected_components": [fp.name for fp in final_state.frozen] if final_state is not None else [],
            },
            "args": vars(args),
        }
        if out_ref is not None and best_state_ref is not None:
            payload["stage2"] = {
                "root_visits": int(out_ref["root_visits"]),
                "best_corr": float(out_ref["best_reward"]),
                "best_components": [fp.name for fp in best_state_ref.frozen],
                "trajectory": stage2_metrics,
            }

        with open(metrics_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[metrics] Wrote metrics JSON to: {metrics_path}")



if __name__ == "__main__":
    main()
