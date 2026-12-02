# Contributing to BishLM

Thanks for wanting to help. BishLM is a small model built to be read and learned from, so the bar for a change is: does it keep the code easy to follow, and does a test show it works?

## Ways to help

- **Report a bug.** Open an issue with the bug report form. Include the command you ran, the full error, your OS, Python and PyTorch versions, and the device (MPS, CUDA or CPU).
- **Suggest an idea.** Open an issue with the feature request form before writing a big change, so we can agree on it first.
- **Fix something.** Small fixes (typos, docs, clearer comments, a failing edge case) can go straight to a pull request.
- **Share a result.** Trained BishLM on another dataset or a bigger preset? Open an issue with your numbers and a sample. Results like that are welcome.

## Set up

You need Python 3.10 or newer.

```bash
git clone https://github.com/bishrulhaq/BishLM.git
cd BishLM
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The tests run on CPU, MPS or CUDA and finish in a few minutes. Make sure they pass before you start, so you know any failure later comes from your change.

## Making a change

1. Fork the repo and create a branch from `master`, for example `fix-kda-chunking`.
2. Keep the change focused. One fix or one idea per pull request.
3. Add or update a test in `tests/` that shows the change works. Each test in this repo checks one claim, and new ones should do the same.
4. Run `python -m pytest -q` and make sure everything passes.
5. If you change how something is used, update `README.md` too.
6. Open a pull request and fill in the template.

## Style

- Plain PyTorch, no extra frameworks. New dependencies need a good reason.
- Write code a beginner can follow. Short functions, clear names, and a comment where the maths is not obvious.
- Every idea keeps its on/off switch in `bishlm/config.py`, so it can be compared with and without.
- Do not commit data, checkpoints or run folders (`data/`, `models/`, `runs/`). They are in `.gitignore`.

## Licence

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE) that covers this project.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Please be kind and patient, especially with people who are just starting out.
