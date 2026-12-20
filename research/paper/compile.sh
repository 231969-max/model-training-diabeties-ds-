#!/usr/bin/env bash
# Builds latex/main.pdf with TeX Live in Docker, using pdfLaTeX as Overleaf does.
set -euo pipefail
cd "$(dirname "$0")/latex"

# Docker caches this image, so only the first run downloads anything.
docker build -q -t diabetes-paper-tex - <<'EOF'
FROM texlive/texlive:latest-medium
RUN for m in https://texlive.info/tlnet https://ftp.fau.de/ctan/systems/texlive/tlnet https://mirror.ctan.org/systems/texlive/tlnet; do \
      tlmgr --repository $m install elsarticle && break; done; kpsewhich elsarticle.cls
EOF

dir=$(pwd -W 2>/dev/null || pwd) # Windows path under Git Bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$dir:/w" -w /w diabetes-paper-tex \
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
