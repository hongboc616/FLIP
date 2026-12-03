# FLIP

This project is the codes for the paper [**"FLIP: Fast and Accurate Global Lipschitz Estimation for Large Feedforward Networks"**](https://arxiv.org/abs/2612.04353). This work is honored to be selected as a **NeurIPS 2026 Oral paper** and enables global Lipschitz constant estimation for large-scale neural networks with over 100M parameters in seconds.

This project incorporates seven methods for estimating the Lipschitz constants of neural networks. The sources of their implementations are as follows:

- `methods/FLIP` contains the core **FLIP** method, which implements the algorithms proposed in our paper, enabling significantly faster Lipschitz estimation for large neural networks.

- `methods/naive_upper_bound.py` is a naive baseline for the Lipschitz constant, which multiplies the spectral norms of the weight matrices across all layers of the network.

- `methods/SeqLip` is cloned from [SeqLip](https://github.com/avirmaux/lipEstimation).

- `methods/LipSDP` is a pure Python implementation based on [LipSDP](https://github.com/arobey1/LipSDP).

- `methods/ECLipsE` is cloned from [ECLipsE](https://github.com/YuezhuXu/ECLipsE/tree/main/src/eclipse_nn).

- `methods/LipDiff` is cloned from [LipDiff](https://github.com/z1w/LipDiff/tree/410e84345ed95dad4dac49b7572337ce1411fca9).

- `methods/lipMIP` is cloned from [lipMIP](https://github.com/gandhiy/lipMIP).

## Installation and Requirements

This project was tested with Python 3.9. The standard dependencies are listed in `requirements.txt` and can be installed using the following command:

```bash
git clone --recurse-submodules https://github.com/hongboc616/FLIP.git
cd FLIP
pip install -r requirements.txt
```

Additionally, running LipSDP and ECLipsE requires the MOSEK solver with a license. Apply for an academic license at [MOSEK Academic Licenses](https://www.mosek.com/products/academic-licenses/). Place the license file at `~/mosek/mosek.lic` on Linux/macOS.

## Conduct Experiments

### Main Experiment

Run the following shell commands to estimate the Lipschitz constants of various neural networks using eight algorithms: `FLIP`, `Naive Upper`, `ECLipsE-fast`, `ECLipsE`, `LipSDP-layer`, `LipSDP-neuron`, `SeqLip`, and `LipDiff`. The default seed is 1.

- `experiment_random_medium_nn.sh`: Lipschitz estimation on randomly generated medium networks (width 300), with depths ranging from 2 to 100. The results are saved to `results/random_medium_nn.jsonl`.

- `experiment_random_large_nn.sh`: Lipschitz estimation on randomly generated large networks (width 1000), with depths ranging from 2 to 100. The results are saved to `results/random_large_nn.jsonl`.

- `train_on_svhn.sh`: Download the SVHN dataset to `data/` and train large networks (width 1000) on it, with depths ranging from 2 to 60. The model weights are saved in `trained_weights/` directory.

- `experiment_trained_nn.sh`: Lipschitz estimation on the resulting trained large networks. The results are saved to `results/trained_nn.jsonl`.

- The following commands plot the Lipschitz estimates and runtimes of each algorithm against network depth using the experiment logs. The generated figures are saved in the `figures/` directory.

```bash
python scripts/plot_results_vs_depth.py --log results/random_medium_nn.jsonl
python scripts/plot_results_vs_depth.py --log results/trained_nn.jsonl
python scripts/plot_results_vs_depth.py --log results/random_large_nn.jsonl
```

### Sanity Check

Use LipMIP to derive intervals containing the exact Lipschitz constants of small networks for sanity checks on FLIP. Since LipMIP relies on the Gurobi solver with a license, `gurobipy==11.0.3` must be installed separately. A Gurobi license can be obtained at [Gurobi-academic-license](https://www.gurobi.com/academia/academic-program-and-licenses/).

- `LipMIP_depth.sh`: Perform sanity checks on networks with a fixed width of 10 and varying depths (2–7). The results are saved to `results/sanity_check_lipmip_depth.jsonl`.

- `LipMIP_width.sh`: Perform sanity checks on networks with a fixed depth of 3 and varying widths (6–20). The results are saved to `results/sanity_check_lipmip_width.jsonl`.

## License

This project is licensed under the Apache License 2.0 License. See the [LICENSE](https://github.com/hongboc616/FLIP/blob/main/LICENSE) file for details.
