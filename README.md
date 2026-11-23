# IQCP benchmark

Code and data for the computational results of the paper on the inverse
quickest 1-center problem (IQCP) on trees with simultaneous modification of
lead times and capacities (reduction and augmentation settings). The
algorithms of the paper are compared with Gurobi on an exact mixed-integer
model of the full problem stated in the paper.

## Files

```
iqcp/instance.py         instances, random generators (rrt, cat, rrt-hc, cat-hc, catA2, star)
                         and the instance of Examples 1-4 (paper_example)
iqcp/pwl.py              piecewise-linear functions and the tree covering dynamic program
iqcp/algorithms.py       the four algorithms of the paper (alg1 ... alg4 in the code)
iqcp/gurobi_model.py     the MIQCP of the paper ("basic", the default) and the
                         variant "tight" (constraint-wise big-M, conic form for augmentation)

run_examples.py          Examples 1-4: algorithms and Gurobi against the hand computation
                         -> EXAMPLES_REPORT.txt
solve_my_data.py         solve one instance typed into the table at the top of the file
run_all.py               the whole benchmark: checks, experiments, tables, figure
                         -> results/, latex/, VALUES_FOR_PAPER.txt
run_bench.py             the individual experiments (used by run_all.py)
make_tables.py           results/*.jsonl -> latex/ (tables, figure)
compare_models.py        the two Gurobi formulations on the benchmark instances
                         -> COMPARE_MODELS.txt
tests/validate_lp.py     independent LP check of the algorithms

latex_src/               LaTeX drafts of Section 5 and of the model (final text: the paper)
```

## Installation

Python 3.9 or newer and an academic Gurobi licence.

```bash
pip install -r requirements.txt        # numpy, scipy, matplotlib, gurobipy
grbgetkey <your-licence-key>
```

## Running

* Examples of the paper: `python run_examples.py` (a few seconds).
* Whole benchmark: `python run_all.py` (several hours). Settings are at the
  top of `run_all.py` (time limit 30 s per Gurobi run, number of instances);
  sizes are in `run_bench.py` (n = 100, 200, 500, 1000, 2000, 5000, 10000;
  up to 2000 for catA2). Finished runs in `results/` are kept, so an
  interrupted run continues where it stopped; delete `results/` to start
  from scratch.
* Tables and figure only, from the existing results: `python make_tables.py`.

The results in `results/` were obtained on an Intel Core i7-10610U
(1.80 GHz, 16 GB, Windows 11) with Python 3.13.7 and Gurobi 12.0.3, using one
thread.
The paper uses the "basic" Gurobi model (`GUROBI_FORMULATION = "basic"` in
`run_bench.py`, the default); the "tight" variant is experimental and is not
used in the paper (see `COMPARE_MODELS.txt`).
