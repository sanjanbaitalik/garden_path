# Garden Path Recovery in Causal vs. Masked Language Models

An experiment pipeline for an ACL Student Research Workshop paper investigating how autoregressive (causal) and masked language models process and recover from garden-path sentences.

## Research Questions

1. Do causal LMs show a spike in surprisal at the disambiguating word of a garden-path sentence relative to matched controls?
2. How quickly do causal LMs recover after the disambiguation point?
3. How do masked LMs differ when scored with pseudo-log-likelihood and full-sentence attention/hidden-state analyses?
4. Which signals are most reliable: token surprisals / pseudo-surprisals, hidden-state geometry, or attention redistribution?

## Setup

### Requirements

- Python >= 3.9
- CUDA-capable GPU recommended (RTX 3070 or equivalent); CPU works but is slower
- ~4 GB disk for model weights (downloaded on first run)

### Installation

```bash
# Create a virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Activate (Linux/macOS)
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset Format

Place your stimulus CSV at `data/raw/garden_path_stimuli.csv`. Required columns:

| Column | Type | Description |
|--------|------|-------------|
| `item_id` | str | Unique identifier for the stimulus item |
| `structure_type` | str | `NP/Z`, `NP/S`, or `MV/RR` |
| `condition` | str | `ambiguous`, `unambiguous`, `negated`, or `blocked` |
| `sentence` | str | Full sentence text |
| `disambiguation_word` | str | The disambiguating word |
| `disambiguation_word_index` | int | 0-based index of disambiguation word in whitespace-split sentence |
| `ambiguous_region_start` | int | Start index of the ambiguous region |
| `ambiguous_region_end` | int | End index of the ambiguous region |
| `notes` | str (optional) | Additional notes |
| `source` | str (optional) | Source reference |

### Example

```csv
item_id,structure_type,condition,sentence,disambiguation_word,disambiguation_word_index,ambiguous_region_start,ambiguous_region_end
npz_01,NP/Z,ambiguous,While the man hunted the deer ran into the woods,ran,6,3,5
npz_01,NP/Z,unambiguous,While the man hunted the deer it ran into the woods,ran,7,3,5
```

### Structure Types

- **NP/Z**: "While the man hunted the deer ran into the woods" — *the deer* is temporarily parsed as the object of *hunted*.
- **NP/S**: "The doctor told the patient that he was having trouble with to leave" — *the patient* is temporarily parsed as indirect object.
- **MV/RR**: "The horse raced past the barn fell" — *raced* is temporarily parsed as the main verb instead of a reduced relative.

## Running the Pipeline

### 1. Validate your dataset

```bash
python -m src.scripts.validate_dataset --input data/raw/garden_path_stimuli.csv
```

### 2. Run individual steps

```bash
# Causal model scoring
python -m src.scripts.run_causal --config configs/experiment.yaml

# Masked model scoring (PLL)
python -m src.scripts.run_masked --config configs/experiment.yaml

# Hidden-state analysis
python -m src.scripts.run_hidden_state_analysis --config configs/experiment.yaml

# Attention analysis
python -m src.scripts.run_attention_analysis --config configs/experiment.yaml

# Aggregate results and compute statistics
python -m src.scripts.aggregate_results --config configs/experiment.yaml

# Generate figures
python -m src.scripts.make_figures --config configs/experiment.yaml
```

### 3. Run the full pipeline

```bash
python -m src.scripts.run_all --config configs/experiment.yaml
```

To skip specific steps (0-indexed):

```bash
python -m src.scripts.run_all --config configs/experiment.yaml --skip 3 4
```

## Configuration

Edit `configs/experiment.yaml` to control:

- **Model selection**: which models to run (leave empty for all)
- **Device**: `auto`, `cpu`, `cuda`, or `cuda:0`
- **Batch size**: for PLL scoring
- **Recovery parameters**: `epsilon` (threshold), `k` (consecutive words), `window_W` (post-disambiguation window)
- **Hidden-state extraction**: on/off, which layers
- **Attention extraction**: on/off
- **Bootstrap CI**: number of iterations, confidence level
- **Figure settings**: DPI, formats, font size

Edit `configs/models.yaml` to add or remove models.

## Output Files

After a full run, `outputs/` will contain:

### Tables (`outputs/tables/`)

| File | Description |
|------|-------------|
| `causal_surprisal.csv` | Per-word surprisal for all causal models |
| `masked_pseudo_surprisal.csv` | Per-word pseudo-surprisal for all masked models |
| `causal_disambiguation_spike.csv` | Disambiguation spike deltas (causal) |
| `masked_disambiguation_spike.csv` | Disambiguation spike deltas (masked) |
| `causal_recovery_metrics.csv` | Recovery lag and excess surprisal (causal) |
| `masked_recovery_metrics.csv` | Recovery lag and excess surprisal (masked) |
| `causal_recovery_curves.csv` | Per-position surprisal differences for plotting |
| `hidden_state_distances.csv` | Layer × position hidden-state distances |
| `attention_summary.csv` | Attention entropy and mass diagnostics |
| `bootstrap_ci.csv` | Bootstrap confidence intervals |
| `summary_report.md` | Automatic markdown summary |

### Figures (`outputs/figures/`)

- Surprisal curves per model and structure type
- Disambiguation spike bar charts
- Recovery curves
- Hidden-state distance heatmaps
- Attention summary heatmaps
- Model comparison bar charts

All saved as both PNG and PDF.

### Caches (`outputs/caches/`)

Pickled intermediate results for each model, so long runs can be resumed.

## Reproducibility

- Set `seed: 42` in the config (default).
- All random operations use the configured seed.
- Cached results ensure identical outputs across runs.
- Model inference is deterministic with `torch.no_grad()`.

## Limitations

- **Masked LMs are not true incremental processors.** PLL scores are bidirectional estimates, not left-to-right surprisal. This is a fundamental methodological difference, not a bug.
- **Attention is a secondary diagnostic.** The primary claims should rely on surprisal and hidden-state metrics.
- **Word alignment is whitespace-based.** Contracted forms or hyphenated compounds may need special handling.
- **Inference only.** No models are trained or fine-tuned.

## Project Structure

```
├── configs/
│   ├── models.yaml          # Model registry
│   └── experiment.yaml      # Experiment configuration
├── data/
│   └── raw/                  # Place stimulus files here
├── src/
│   ├── utils/                # I/O, alignment, stats, plotting, logging
│   ├── data/                 # Schema, loading, validation
│   ├── models/               # Causal and masked LM runners
│   ├── analysis/             # Metrics: surprisal, PLL, hidden states, attention, recovery
│   └── scripts/              # CLI entry points
├── tests/                    # Unit tests
├── outputs/                  # Generated results
├── requirements.txt
├── pyproject.toml
└── README.md
```

## License

For academic use. If you use this code, please cite the associated ACL SRW paper.
