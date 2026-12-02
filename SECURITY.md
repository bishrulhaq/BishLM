# Security Policy

## Supported versions

BishLM is a learning project. Only the latest code on the `master` branch and the latest [release](https://github.com/bishrulhaq/BishLM/releases) get fixes.

| Version | Supported |
| ------- | --------- |
| `master` and latest release | Yes |
| Older commits and releases | No |

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub: go to the [Security tab](https://github.com/bishrulhaq/BishLM/security) and choose **Report a vulnerability**. If that is not available, use the contact form at https://bishrulhaq.com/contact and say it is a security report.

Please include:

- what the problem is and where it is (file and line, if you know),
- steps or a small script to reproduce it,
- what an attacker could do with it.

You should get a first reply within 7 days. Once the problem is confirmed, a fix will be released as soon as possible, and you will be credited in the release notes unless you ask not to be.

## Model checkpoints

PyTorch checkpoints (`.pt` files) can run code when they are loaded. Only load checkpoints you trust:

- `download_model.py` checks the SHA-256 hash of `bishlm-v1.zip` before it unpacks anything. Do not skip that check.
- Do not load `.pt` files from strangers with `chat.py`, `sample.py`, `export_model.py` or `check_length.py`.

Reports about unsafe loading paths are welcome.
