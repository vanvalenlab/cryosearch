# cryosearch

cryosearch is a command-line tool for searching candidate protein components against cryo-EM density maps. It uses PyTorch FFT correlation scoring and Monte Carlo Tree Search (MCTS) to place and redock multi-protein assemblies from PDB files. Monomer correlation scoring with cryosearch is a drop-in replacement for situs colores. MCTS with cryosearch and AFDB databases allows one to dock large complexes corresponding to unknown cryoET densities.


## Install

```bash
uv tool install git+https://github.com/vanvalenlab/cryosearch.git
```

Then run:

```bash
cryosearch --help
```

## Commands

```bash
cryosearch --help
cryosearch --version
cryosearch mcts --help
cryosearch postprocess --help
```

`cryosearch mcts` docks candidate PDBs into a target MRC map.

`cryosearch postprocess` resolves chain-level clashes, exports an accepted chain database, and redocks that reduced set with MCTS.

The package also installs direct aliases:

```bash
cryosearch-mcts --help
cryosearch-postprocess --help
```

## Dock With MCTS

```bash
cryosearch mcts /data/map.mrc \
  --db /data/pdb_db \
  --n-components 2 \
  --device cpu \
  --iters 50 \
  --top-k 100 \
  --batch-size 64 \
  --seed 0 \
  --out-joint-pdb /data/out/best_complex.pdb \
  --metrics-json /data/out/metrics.json
```

Required arguments:

- `mrc`: target cryo-EM map in MRC format
- `--db`: directory of `.pdb` files or a text manifest with one path per line
- `--n-components`: number of components expected in the final assembly

Common options:

- `--device`: Torch device, for example `cpu` or `cuda:0`
- `--deg-fine`, `--deg-coarse`: rotation search granularity
- `--iters`, `--top-k`, `--batch-size`: search budget and screening width
- `--monomer-screen`, `--monomer-top`, `--monomer-cache`: optional monomer pre-screen before MCTS
- `--graph`: optional JSON structural-similarity graph to bias proposals
- `--foldseek-search`, `--foldseek-clusters`: Foldseek-derived weighted or clustered proposal graphs
- `--refine-top`, `--refine-iters`: second-pass refinement on proteins seen in top solutions
- `--out-joint-pdb`: write the best assembled complex
- `--metrics-json`: persist the search trace and final selections

Run the full help:

```bash
cryosearch mcts --help
```

## Foldseek-Guided Proposals

CryoSearch can turn Foldseek similarities into a weighted proposal graph. Once
MCTS finds a promising component, structurally similar proteins are proposed
more often; cryo-EM correlation is still the optimization objective.

Generate an all-vs-all Foldseek table:

```bash
foldseek easy-search /data/pdb_db /data/pdb_db /data/foldseek.tsv /data/foldseek_tmp \
  --exhaustive-search 1 \
  --format-output query,target,qtmscore,ttmscore
```

Then pass it directly to MCTS:

```bash
cryosearch mcts /data/map.mrc \
  --db /data/pdb_db \
  --n-components 4 \
  --foldseek-search /data/foldseek.tsv \
  --foldseek-format query,target,qtmscore,ttmscore \
  --foldseek-score min-tm \
  --foldseek-min-score 0.35 \
  --foldseek-max-neighbors 128 \
  --graph-strength 0.90 \
  --monomer-screen \
  --proposal-seed-top-monomer \
  --proposal-seed-first
```

`--graph-strength` ranges from `0` (uniform proposals) to `1` (similar proteins
only when neighbors exist); intermediate values retain exploration. Foldseek
cluster TSVs are also accepted with `--foldseek-clusters`. Custom token scores
can be used by naming their column in both `--foldseek-format` and
`--foldseek-score`, for example `query,target,token_score` and `token_score`.

## Postprocess And Redock

```bash
cryosearch postprocess /data/map.mrc \
  /data/reference_complex.pdb \
  /data/candidate_pdbs \
  /data/out/redocked_complex.pdb \
  --device cpu \
  --mcts-iters 300
```

Required arguments:

- `mrc`: target cryo-EM map in MRC format
- `reference_pdb`: starting complex whose chains are cleaned up first
- `pdb_folder`: folder of candidate PDB files to scan chain-by-chain
- `output_pdb`: final redocked complex PDB

Common options:

- `--postprocessed-pdb`: write the accepted-chain intermediate PDB to a specific path
- `--chain-db-dir`: store accepted chains as a per-chain docking database
- `--clash-distance`, `--max-clash-fraction`: chain clash filtering controls
- `--mcts-n-components`: number of accepted chains to place during redocking
- `--mcts-iters`, `--mcts-c-uct`: redocking MCTS budget and exploration
- `--mcts-top-pdb-dir`: write top retained redocking solutions

Run the full help:

```bash
cryosearch postprocess --help
```

The old `postprocessing_v2.py` workflow has been folded into `cryosearch/postprocessing.py`; there is now one production postprocessing module.

## Optional Embedding Bias

`cryosearch mcts` can optionally bias proposals with external APT embeddings. Install that dependency separately and then use the `--similarity-*` flags.

```bash
uv pip install /path/to/apt_embeddings_repo
```

If the package is not installed globally, point CryoSearch at a local checkout:

```bash
cryosearch mcts /data/map.mrc \
  --db /data/pdb_db \
  --n-components 2 \
  --similarity-apt-path /path/to/apt_embeddings_repo
```

## What Is Packaged

This repo intentionally tracks only the runtime package, packaging metadata, and CLI documentation. It does not ship cryo-EM maps, PDB databases, downloaded search tooling, notebooks, generated outputs, or local build artifacts.

- `cryosearch/cli.py`: top-level `cryosearch` command dispatcher
- `cryosearch/mcts_dock.py`: `cryosearch mcts` implementation
- `cryosearch/postprocessing.py`: `cryosearch postprocess` implementation
- `cryosearch/colores.py`: MRC/PDB parsing and FFT docking primitives
- `pyproject.toml`: package metadata and console entry points
