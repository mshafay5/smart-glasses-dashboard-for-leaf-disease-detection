# Security and private data

This project is a local demonstration application. The browser server binds to loopback, and the receiver is intended for a trusted local network. Do not expose its ports to the internet or forward them through a router. The local RTMP publisher arrangement is not an authenticated multi-user service.

Inspection data stays under `data/Dashboard/`, and logs stay local. These folders are ignored by Git. Other users with filesystem access to the PC can still access them; choose appropriate device and account permissions for your deployment.

The original training dataset is private and is not included. Do not commit captured video, extracted images, annotations, inspection catalogs, secrets, environment files, or access tokens. Before sharing logs, remove plant identifiers, local paths, and other private information.

Use the documented package sources and verify the bundled model against its manifest. PyTorch checkpoint loading can execute code, so load only trusted models. Receiver download verification identifies the pinned release file; it does not authorize disabling Windows protections.

For a security concern, use GitHub's private vulnerability reporting if available for this repository. Otherwise contact the maintainer through an available private channel before publishing sensitive details. Public issues should contain a minimal, redacted description without credentials or exploitable private deployment information.
