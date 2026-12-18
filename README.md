# split-brain-minimal-cut-sets

Code and results for the paper "Minimal failure cut sets for split-brain risk assessment and redundancy planning in redundant control systems" by Kostiantyn Sinko, Dmytro Sinko, Hryhoriy Kravtsov and Volodymyr Artemchuk (submitted).

A split brain happens when parts of a redundant system lose contact and each part keeps acting as the master. Whether it can happen depends on shared infrastructure, such as carrier channels between sites, hosts that carry several service instances and power feeders that carry several hosts. The paper treats split brain as a non-coherent top event over these failure units, enumerates its minimal cut sets up to size 3, uses the sum of cut set probabilities as a risk estimate and as an objective for redundancy planning, and applies all of it to a SCADA system with a main and a backup control centre.

The repository has two parts.

- `splitcut/` is a small reusable tool. It reads a cluster model from a JSON file and prints the minimal cut sets, the risk, the most likely split scenarios and the Fussell–Vesely importance of each unit.
- `experiments/` holds the scripts that produced every table and figure of the paper and its supplementary material, with their raw outputs in `experiments/results/`.

## Install

Python 3.10. The experiments were run with the versions in `requirements.txt`.

```
pip install -r requirements.txt
```

`splitcut` needs only networkx and numpy. PyTorch is needed only for the graph neural network parts of `experiments/e9_scale.py`, which the paper does not report.

## The splitcut tool

```
PYTHONPATH=. python -m splitcut examples/scada_two_centres.json
```

The example is a simplified dispatch SCADA with a main and a backup control centre and one substation node, 12 nodes and 42 units. It is smaller than the 19-node model of Section 7 of the paper, which is built in code by `experiments/e8r_scada.py`. The output starts like this.

```
12 nodes, 22 edges, 42 units, types A, B, C
minimal cut sets up to size 3: 77 {1: 0, 2: 4, 3: 73}, 0.06 s
distance to split: 2
split risk, sum over cut sets: 3.013e-05

most likely split scenarios
  1.50e-05   49.8%  channel BCC-MCC + host sub-gw
  5.00e-06   16.6%  channel BCC-MCC + channel BCC-SUB
```

Options are `--k` for the largest cut set size (1 to 3), `--top` for the number of rows, `--mc N` for a Monte Carlo check with N samples and `--json FILE` to save everything.

A model file lists nodes with a type and optionally a site, host and feeder, the edges, and the failure units.

```json
{
  "types": ["A", "B", "C"],
  "nodes": [
    {"id": "SCADA-1", "type": "A", "site": "MCC", "host": "srv-scada1", "feeder": "MCC-1"}
  ],
  "edges": [["SCADA-1", "SCADA-2"]],
  "auto_units": {"link": {"intra": 1e-4, "inter": 5e-4}, "channel": 1e-3, "host": 2e-3, "feeder": 5e-4},
  "q_override": {"channel BCC-MCC": 5e-3},
  "units": [
    {"name": "shared duct", "q": 1e-4, "edges": [["SCADA-1", "B-SCADA-1"]], "nodes": []}
  ]
}
```

`auto_units` creates a unit for every link, every pair of linked sites, every host and every feeder. `q_override` changes the unavailability of a generated unit by name. `units` adds any other unit, such as a shared cable duct, as the set of edges and nodes it takes down. Each q is the fraction of time the unit is down. The values in the example are order-of-magnitude assumptions, not field data.

The enumeration is exact up to the chosen size. It prunes the search with graph bridges and XOR cycle labels. In Table 1 of the paper the brute-force bound needs 13 times more evaluations of the split predicate than the pruned search at 37 units, 74 times more at 202 units and 242 times more at 845 units.

Limits of the tool.

- Cut sets larger than 3 are not listed, so a cluster whose smallest cut set has 4 units gets a risk of zero.
- The risk is the rare-event sum over the listed cut sets. With independent failures and all cut sets this sum bounds the split probability from above, but after truncation at size 3 it is an approximation. In the SCADA case of the paper it was 20% above a Monte Carlo estimate at tenfold unavailabilities.
- Failures are assumed independent. A common cause has to be added as its own unit.
- In pure Python the enumeration took about 30 s at 424 units and about 5 minutes at 845 units on a laptop.

The test compares the fast enumeration with brute force on 40 random clusters, each with links only and with all four kinds of units. It runs in about 1.5 minutes.

```
PYTHONPATH=. python tests/test_exact.py
```

## Experiments

Run every script from `experiments/`. Scripts write into `experiments/results/`, so running one overwrites the published file of the same name. Copy the repository first if you want to compare. Several scripts print their progress and summaries in Ukrainian, and `fig1_scaling_en.py` parses those lines, so the labels were kept as they were when the results were produced. Times are wall times on a laptop, per worker where the script is split into workers, taken from the logs of the original runs or from the checks below. Rows marked not timed were not measured.

| Paper item | Script | Result files | Time |
|---|---|---|---|
| Section 1 and S1, edge distance against infrastructure failures (13.9% and 11.4%) | `motivation/infra_distance.py 3000 0.12` and `... 3000 0.25` | `motivation/results/result_pout_0.12.txt`, `result_pout_0.25.txt` | 3 min per setting |
| Section 5, accuracy, 120 of 120 matches with brute force | `test_mcs_fast.py` | printed | 30 s |
| Table 1, Fig. 1 | `e1c_scaling_paired.py`, `fig1_scaling_en.py` | `e1c_idle.txt`, `figures/fig1_scaling_en.*` | about 2 h |
| Section 5 and S3, on-line family, time at 140 to 400 nodes, incremental update | `e9_scale.py run`, `e9_scale.py dense`, `e9_scale.py tables` | `e9_raw.jsonl`, `e9_dense.jsonl`, `e9_scale.json`, `e9_scale.txt` | hours, with a 900 s limit per cluster |
| Table S1, sizes of the cluster families | `gen_table.py` | printed | 2 s |
| Table 3, S4, S5, S10 (Table S3) | `e3m_full.py small|alt w 3`, then `e3m_analyze.py`, `e3m_final.py`, `e3m_stats2.py`, `e3m_table.py` | `e3m_small_w*.json`, `e3m_alt_w*.json`, `e3m_summary.txt`, `e3m_final.txt`, `e3m_stats2.txt` | about 9 h per worker |
| First run of the comparison, S4, S5, S7 site event | `e3b_baselines.py 30 100000 w 6`, `e3b_analyze.py`, `e3d_reeval.py w 6`, `e3d_analyze.py` (after `e3j_central_reeval.py`) | `e3b_*`, `e3d_*` | about 1.3 h per worker each |
| S5, centrality on the first run | `e3h_review.py w 4`, `e3h_analyze.py`, `e3j_central_reeval.py w 2` | `e3h_*`, `e3j_*`, `e3d_summary_v2.txt` | 1.2 h and 6 min per worker |
| S5, harm of the local rule, paired test | `e3i_naive_paired.py w 3` | `e3i_*` | 6 min per worker |
| S6, greedy failures and partial enumeration | `e3e_greedy_fix.py` | `e3e_greedy_fix.*` | not timed |
| S6, carrier cost 2 and 5 | `e3h_review.py`, `e3h_analyze.py` | `e3h_*` | as above |
| S8 (Table S2), larger clusters | `e3c_larger.py 18 100000 w 6`, `e3f_reeval_large.py w 6`, `e3l_random_large.py w 6`, `e3g_analyze.py` | `e3c_*`, `e3f_*`, `e3fa_*`, `e3l_*`, `e3g_summary.*` | 2 to 3 h per worker |
| Section 6.4 and S9, unavailabilities divided by 10 and 100 | `e3k_qscale.py w 3`, `e3k_analyze.py` | `e3k_*` | 30 min per worker |
| Section 7, Fig. 2, Tables 4 and 5, S11.1 | `e8r_scada.py`, `e8r_fig.py`, `e8r_b4k4.py` | `e8r_scada.*`, `e8r_b4k4.*`, `figures/fig_scada_en.*` | about 15 min on 3 cores |
| Section 7.3 and S11.2, arbiter | `e8r_extra.py`, `e8r_arb4.py` | `e8r_extra.*`, `e8r_arb4.*` | not timed |
| Section 7.4 and S11.3, uncertain q and beta factor | `e8rb_uncertainty.py`, `e8rc_unit_unc.py`, `e8rd_beta.py` | `e8rb_uncertainty.*`, `e8rc_unit_unc.json`, `e8rd_beta.*` | `e8rd_beta.py` about 25 min, the others not timed |
| Section 7.2, simulation at tenfold q | `e8t_mc.py 10000000` | `e8t_mc.*` | not timed |
| Section 7.5 and S11.4, separate networks | `e8s_segregated.py`, `e8u_extra.py` | `e8s_segregated_K3.*`, `e8u_extra.*` | not timed |

`run_all.sh` lists the commands in an order that respects the dependencies between scripts. Some scripts read the output of earlier ones. `e3d_reeval.py` re-evaluates the plans of `e3b_baselines.py`, `e3m_full.py` reuses the clusters of `e3d_reeval.py`, and `e3f_reeval_large.py` re-evaluates the plans of `e3c_larger.py`.

The shared code is in `core.py` (cluster generator, units, brute-force distance), `mcs.py` (brute-force enumeration), `mcs_fast.py` (the pruned enumeration of Section 4) and `infra.py` (units as objects, risk, Monte Carlo and redundancy measures). `e9_scale.py` imports `gnn_data.py` for the cluster generator of its test graphs and `e2_early_warning.py` for one helper, and `gnn_train.py` only for the parts that the paper does not use.

Two notes on the raw files. `e3k_w2.txt` ends with a traceback from a division by zero in a progress line for a cluster without cut sets. The script was fixed, the remaining clusters of that worker were run again and are in `e3k_w3` to `e3k_w5`, and `e3k_summary.txt` covers all 30 clusters. `e3m_stats2.txt` was produced with scipy 1.14.1, and a run with scipy 1.15.3 differs only in the version line. `e3d_summary.txt` comes from an earlier version of `e3d_analyze.py`, and the current version, which also reads the centrality results of `e3j_central_reeval.py`, writes `e3d_summary_v2.txt`. The files `e3fa_*` come from a second pass of `e3f_reeval_large.py` with `E3F_PREFIX=e3fa`, which skips the clusters already present in `e3f_*`. A single complete run writes everything to `e3f_*`. `e8r_scada.json` and `e8r_scada.txt` were regenerated for this repository with the published code, because the copy kept from the original run predates the final arbiter model. The regenerated file gives the numbers of the paper, 46 split cut sets with a risk of 4.1·10⁻⁷ and, with the arbiter, 42 loss-of-control cut sets with a risk of 1.43·10⁻⁷.

## Checks before publishing

The published code was run again from a clean copy of this repository with the versions in `requirements.txt`.

- Both tests pass, and `test_mcs_fast.py` reports 120 of 120 matches with brute force.
- `e3m_analyze.py`, `e3m_final.py`, `e3b_analyze.py`, `e3d_analyze.py`, `e3h_analyze.py`, `e3k_analyze.py` and `e3g_analyze.py` reproduce their summary files byte for byte from the raw results.
- `e1c_scaling_paired.py 1 2 3` gives the same evaluation counts, cut sets and matches as the first three rows of `e1c_idle.txt`, and `fig1_scaling_en.py` gives a pixel-identical Fig. 1.
- `motivation/infra_distance.py` gives the same numbers as the published files. Under numpy 2 the old version printed them as `np.float64(...)`, and the print now converts them to plain floats.
- `gen_table.py` prints the ranges of Table S1.
- `e8r_scada.py` gives the numbers of Section 7 (see the note above), and the first two rows of `e8rd_beta.py` match the published file.

## Citation

K. Sinko, D. Sinko, H. Kravtsov, V. Artemchuk, Minimal failure cut sets for split-brain risk assessment and redundancy planning in redundant control systems, submitted. The full reference will be added once the paper is published.

## License

Code under the MIT License (`LICENSE`). Results and figures under CC BY 4.0 (`LICENSE-DATA`).
