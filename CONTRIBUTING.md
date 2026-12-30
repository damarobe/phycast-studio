# Contributing to PhyCAST Studio

Thank you for your interest in contributing to **PhyCAST Interactive Microclimate Studio**!

## Development Setup

1. Fork this repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/phycast-studio.git
   cd phycast-studio
   ```
2. Create an isolated Python 3.10+ environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Launch the local server with hot reload:
   ```bash
   python run.py --reload --no-browser
   ```

## Running Tests

Before opening a Pull Request, ensure the full unit test suite passes:

```bash
python -m unittest discover -s tests -v
```

## Contribution Guidelines

* **Scientific Fidelity:** Preserve thermodynamic consistency in `backend/physics.py` and proper scoring rules in `backend/metrics.py`. Any changes to published study replication numbers in `backend/study_data.py` must be backed by documented experimental runs.
* **Code Style:** Follow PEP 8 with type annotations for Python modules and clean ES6 modular structure for Vanilla JS files.
* **Frontend Zero-Build:** Keep `frontend/` dependency-free (HTML5, CSS3, Vanilla JS, WebGL, Plotly.js CDN) so the app runs immediately via `python run.py` without requiring Node.js build steps.
* **Pull Requests:** Use the provided PR template and describe how you verified your changes.
