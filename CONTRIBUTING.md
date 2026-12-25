# Contributing to Our Frigate Fork

This repository (`christophacham/frigate`) is our maintained fork of Frigate NVR.

- All PRs target `dev` on `origin` (`christophacham/frigate`).
- `upstream` (`blakeblackshear/frigate`) is pull-only for syncing upstream changes. Never push or open PRs upstream.
- See [AGENTS.md](AGENTS.md) for coding standards, test commands, and upstream merge policy.

## Quick Checks

```bash
# Python backend
python3 -u -m frigate.test
ruff format frigate
ruff check frigate
python3 -u -m mypy --config-file frigate/mypy.ini frigate

# Frontend (from web/)
npm run build
npm run lint
npm run prettier:write
```
