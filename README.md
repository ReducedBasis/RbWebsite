# Reduced Basis Methods: Interactive Python Notebooks

**From theory to implementation**

This repository contains the source code and Jupyter notebooks associated with the website:

**https://reducedbasis.github.io/**

The project provides a pedagogical introduction to **Reduced Basis Methods (RBM)** and related **Model Order Reduction (MOR)** techniques, combining mathematical explanations with reproducible numerical experiments in Python.

The main objective is to illustrate how reduced-order methods work in practice and to help users identify methods suited to parameterized partial differential equations and many-query problems.

## Topics

The repository contains material on several reduced-order modelling techniques, including:

- Empirical Interpolation Method (EIM)
- Generalized Empirical Interpolation Method (GEIM)
- Proper Orthogonal Decomposition (POD)
- Singular Value Decomposition and POD
- POD-Galerkin reduced-order models
- POD interpolation (PODI)
- Parameterized-Background Data-Weak (PBDW) methods
- PBDW methods for Helmholtz problems
- Non-Intrusive Reduced Basis methods (NIRB)
- Randomized SVD
- POD-based deep-learning reduced-order models (POD-DL-ROM)

The numerical examples include parameterized problems such as Helmholtz, advection-diffusion and driven-cavity problems.

## Jupyter notebooks

The executable notebooks are stored under

```text
content/post/<topic>/
```

For example:

```text
content/post/eim/
content/post/geim/
content/post/nirb2grid/
content/post/offline/
content/post/pbdw/
content/post/pbdwadv/
content/post/pbdwhelmholtz/
content/post/poddlrom/
content/post/podgalerkin/
content/post/podi/
content/post/rsvd/
```

Each directory may contain:

```text
*.ipynb     Jupyter notebook containing the numerical experiment
*.md        Markdown content used by the website
*.png       Generated figures
*.svg       Generated vector graphics
```

The `.ipynb` files are the executable scientific sources of the numerical examples.

## Installation

Clone the repository:

```bash
git clone --recurse-submodules https://github.com/ReducedBasis/RbWebsite.git
cd RbWebsite
```

A Python virtual environment is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Then start JupyterLab:

```bash
jupyter lab
```

and open the notebook of interest under `content/post/`.

## Reproducibility

Two dependency files are provided:

```text
requirements.txt
requirements-full.txt
```

`requirements.txt` contains the main Python dependencies required by the notebooks.

`requirements-full.txt` records the complete Python environment used during development and is provided to facilitate reproduction of the numerical experiments.

Because individual notebooks may rely on different scientific libraries, users interested in reproducing a specific numerical experiment should also inspect the imports in the corresponding notebook.

## Repository structure

```text
RbWebsite/
├── CITATION.cff
├── codemeta.json
├── LICENSE
├── LICENSE.md
├── README.md
├── requirements.txt
├── requirements-full.txt
│
├── content/
│   └── post/
│       ├── eim/
│       ├── geim/
│       ├── nirb2grid/
│       ├── offline/
│       ├── pbdw/
│       ├── pbdwadv/
│       ├── pbdwhelmholtz/
│       ├── poddlrom/
│       ├── podgalerkin/
│       ├── podi/
│       └── rsvd/
│
├── assets/
├── config/
├── static/
│
└── public/
```

The `content/` directory contains the scientific and pedagogical source material.

The `public/` directory is the generated website and is maintained as a separate Git repository/submodule for deployment through GitHub Pages.

## Building the website

The website is built using **Hugo** and **Hugo Blox Builder**.

With Hugo Extended installed, the website can be generated with:

```bash
hugo
```

For local development:

```bash
hugo server
```

The generated website is written to:

```text
public/
```

## Citation

If you use this website, its Jupyter notebooks, or numerical examples in research or teaching, please cite the project.

Citation metadata are provided in:

```text
CITATION.cff
codemeta.json
```

The current software release is:

**Reduced Basis Methods: Interactive Python Notebooks, version 1.0.0**

Author:

**Elise Grosjean — ENSTA, UMA**

Website:

**https://reducedbasis.github.io/**

Source repository:

**https://github.com/ReducedBasis/RbWebsite**

On GitHub, citation information can also be accessed using **“Cite this repository”**.

For reproducible research, users are encouraged to cite the specific archived version of the repository used in their work.

Persistent identifiers from **Software Heritage** and **HAL** will be added to the citation metadata.

## Scientific scope

Reduced Basis Methods aim to reduce the computational cost of repeatedly solving high-fidelity numerical models, particularly parameterized partial differential equations.

A typical reduced-order modelling workflow consists of an expensive **offline stage**, during which a low-dimensional approximation space is constructed, followed by an efficient **online stage**, in which the reduced model is evaluated for new parameter values.

The notebooks in this repository are intended primarily for teaching, methodological illustration and numerical experimentation rather than for highly optimized production computations.

## Website

The rendered documentation and interactive presentation of the material are available at:

**https://reducedbasis.github.io/**

## Author

**Elise Grosjean**  
ENSTA — UMA

## License

Licensing information is provided in the `LICENSE` and `LICENSE.md` files included in this repository.

## Acknowledgements

The website is generated with Hugo and Hugo Blox Builder.

The project also relies on the Python scientific-computing ecosystem and Jupyter for the reproducible numerical examples.