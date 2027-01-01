# Example analysis

Analysis of the calculations defined in `example_inputs`. The scripts are Jupyter notebooks in the `# %%` format of
[jupytext](https://jupytext.readthedocs.io). The calculated data go to a subdirectory of `outputs` for each script, not
tracked by git.

| Script | Inputs | Content |
|--------|--------|---------|
| `li2.py` | `example_inputs/2li6` | ⁶Li₂ in a magnetic field: scattering length with and without a reaction, Feshbach resonances, levels, bound states |
| `caf_2.py` | `example_inputs/2CaF` | Shielding of CaF collisions in a static electric field: levels, adiabats, elastic, inelastic and reactive rate constants |
| `rbcs_2.py` | `example_inputs/2RbCs` | Microwave shielding of RbCs collisions: adiabats at a fixed orientation, loss over the Rabi frequency and the detuning |
| `nacs_2.py` | `example_inputs/2NaCs` | Double microwave shielding of NaCs collisions: loss and scattering length over the detuning |

## Python environment

Install the analysis package, from the root of the repository:

    python -m venv .venv
    .venv/bin/pip install -e "coupled_chan_py[dev]" ipykernel

## Calculating the outputs

Run the inputs from the root of the repository, as the paths in `save_filepath` are relative to the working directory.
The commands are for bash, the times for 12 threads.

`li2.py`, about 80 s:

    for name in scattering reactive_scattering resonances levels bounds fields; do
        cargo run --release -p coupled_chan_cli -- problem -i example_inputs/2li6/$name.json5
    done

`caf_2.py`, a few seconds without the last two, `adiabats_n_5` about 5 min and `reactive_scattering` over 2 h:

    for name in levels adiabats_n_3 adiabats_van_vleck adiabats_n_5 reactive_scattering; do
        cargo run --release -p coupled_chan_cli -- problem -i example_inputs/2CaF/$name.json5
    done

`rbcs_2.py`, about 20 min, all but a few seconds of it in `loss_detuning`:

    for name in terms_circular terms_linear terms_dipole_dipole loss_detuning; do
        cargo run --release -p coupled_chan_cli -- problem -i example_inputs/2RbCs/$name.json5
    done

`nacs_2.py`, estimated from single points to take about 45 min, half of it in `loss_exchange_3`:

    for name in loss_single loss_exchange_0 loss_exchange_1 loss_exchange_2 loss_exchange_3 scattering_length; do
        cargo run --release -p coupled_chan_cli -- problem -i example_inputs/2NaCs/$name.json5
    done

A calculation can be stopped: the points calculated so far are read, with a warning. Run it again with `--resume` to
calculate only the missing and the failed points. For fewer points, lower `n` in the grid of the input.

Each calculation writes the dataset `outputs/<script>/<name>`. Running it again adds a file to the dataset, which is
useful to add points; of points calculated several times, the reader keeps the newest. After changing anything but the
grid, add `--replace` to the command, which removes the files of earlier runs once the new one has succeeded. Otherwise
the points of both versions are read.

The inputs in `example_inputs/custom` have no script. They define their systems by matrices in the input, without Rust code,
with the problems `custom single l` (`scattering`, `partial_waves`) and `custom` (`coupled_l`), and take a few seconds:

    for name in scattering partial_waves coupled_l; do
        cargo run --release -p coupled_chan_cli -- problem -i example_inputs/custom/$name.json5
    done

The S matrices of `partial_waves` give differential cross sections, for each energy and scattering angle summed over `l`:

    import numpy as np
    from cc_analysis.dataset import read
    from cc_analysis.differential import differential_cross_sections

    data = read("outputs/custom/partial_waves").data
    differential_cross_sections(data, np.linspace(0, np.pi, 181), "l")

## Running the analysis

Open the script as a notebook, in VS Code or in Jupyter with jupytext, with this directory as the working directory. To
only check that it runs, without showing the figures:

    cd example_analysis
    MPLBACKEND=agg ../.venv/bin/python li2.py
    MPLBACKEND=agg ../.venv/bin/python caf_2.py
    MPLBACKEND=agg ../.venv/bin/python rbcs_2.py
    MPLBACKEND=agg ../.venv/bin/python nacs_2.py
