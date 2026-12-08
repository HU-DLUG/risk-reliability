# Risk and Reliability

Course materials for **Risk and Reliability**.

The notebooks are written using [marimo](https://marimo.io/) and the Python environment is managed with [uv](https://docs.astral.sh/uv/).

WSL, Anaconda, and Jupyter are **not required**.

## 1. Initial setup

### Install Git

Install Git if it is not already available on your computer.

- Windows: Git for Windows
- macOS / Linux: use the standard Git installation for your system

Confirm the installation:

```bash
git --version
```

### Install uv

Install `uv` following the official instructions:

https://docs.astral.sh/uv/getting-started/installation/

Confirm the installation:

```bash
uv --version
```

Python does not need to be installed separately. The required Python version is managed by `uv`.

## 2. Clone the course repository

Choose a directory where you want to store the course materials.

For example, on Windows PowerShell:

```powershell
cd $HOME\Documents
git clone https://github.com/HU-DLUG/risk-reliability.git
cd risk-reliability
```

This creates:

```text
Documents
└── risk-reliability
```

On macOS or Linux, clone the repository into any directory you prefer:

```bash
git clone https://github.com/HU-DLUG/risk-reliability.git
cd risk-reliability
```

## 3. Set up the Python environment

From the `risk-reliability` directory, run:

```bash
uv sync
```

This installs the required Python version and packages according to `pyproject.toml` and `uv.lock`.

You do **not** need to activate the virtual environment manually.

## 4. Run a notebook

For example, to open the FORM notebook:

```bash
uv run marimo edit notebooks/01_form_beam.py
```

The notebook will open in your web browser.

You can run cells, change input values, edit the code, and view figures directly in marimo.

## 5. Editing a notebook

A marimo notebook is stored as a Python `.py` file.

If you edit

```text
notebooks/01_form_beam.py
```

and save it, you can open the edited version again with:

```bash
uv run marimo edit notebooks/01_form_beam.py
```

For assignments, you may be asked to create a copy of a notebook before editing it.

For example:

```bash
cp notebooks/01_form_beam.py notebooks/01_form_beam_assignment.py
```

On Windows PowerShell:

```powershell
Copy-Item notebooks/01_form_beam.py notebooks/01_form_beam_assignment.py
```

Then open the copied notebook:

```bash
uv run marimo edit notebooks/01_form_beam_assignment.py
```

## 6. Updating the course materials

When new course materials are published, move to your local repository:

```bash
cd path/to/risk-reliability
```

Then update it with:

```bash
git pull
uv sync
```

Exercise sheets are published as PDF files in the `exercises/` directory (for example, `exercises/exercise-01.pdf`). New exercise sheets are received with `git pull` in the same way.

After that, open the required notebook as usual:

```bash
uv run marimo edit notebooks/01_form_beam.py
```

If you have modified a distributed notebook yourself, `git pull` may report a conflict. For assignments, use a copied notebook whenever instructed so that your own work is kept separate from the distributed course files.

## 7. Typical workflow

After the initial setup, a typical class session only requires:

```bash
cd path/to/risk-reliability
git pull
uv sync
uv run marimo edit notebooks/01_form_beam.py
```

If the Python dependencies have not changed, `uv sync` can usually be omitted.

## Requirements

- Git
- uv
- A web browser

The required Python environment and Python packages are managed by `uv`.
