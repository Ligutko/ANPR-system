#!/usr/bin/env bash
# Build dist/anpr-package.tar.gz: everything the board needs, including bundled models.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
tar -czf dist/anpr-package.tar.gz \
  --exclude='__pycache__' \
  anpr config.toml requirements.txt selfcheck.py pytest.ini \
  deploy data/allowed.csv data/demo_allowed.csv models/cache samples/selfcheck samples/demo tests
ls -lh dist/anpr-package.tar.gz
