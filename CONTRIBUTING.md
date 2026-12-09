# Contributing

Open an issue or pull request with a concrete problem and the behavior you expect. For a bug, include steps to reproduce, Windows/Python versions, glasses model, GPU if relevant, and a redacted error message. Do not attach private datasets, credentials, or complete inspection catalogs.

Use a branch and keep changes focused. Run the relevant tests described in [Development](docs/DEVELOPMENT.md). A change to QR registration, Finish scan, frame freshness, tracking, or persistence should include a regression test for the behavior it fixes.

For frontend changes, verify waiting, active scanning, finished, interrupted, and archived inspection views. Label simulated test observations clearly and keep them out of real session storage.

Do not claim accuracy from the included same-image experiment. Any new evaluation should describe its data, labels, split policy, and independence from training. Only contribute data, code, model artifacts, or artwork that you are authorized to distribute under the applicable terms.

The project is licensed under [AGPL-3.0](LICENSE). Contributions must be compatible with that license and preserve relevant third-party notices.
