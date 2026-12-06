#!/bin/sh
# Builds the static frontend for Vercel: the web page + config.js pointing at the backend.
set -e
mkdir -p public
cp app/static/index.html public/index.html
URL="${BACKEND_URL%/}"
if [ -z "$URL" ]; then
  echo "WARNING: BACKEND_URL is not set; the page will call the API on its own domain." >&2
fi
printf 'window.LIPCHECK_API = "%s";\n' "$URL" > public/config.js
echo "Frontend built for backend: ${URL:-<same origin>}"
