FROM node:22-bullseye

# Debian 11 left LTS on 2026-08-31 and its security pool was removed from
# security.debian.org. archive.debian.org serves the same signed suites.
RUN sed -i -E 's#http://(deb|security)\.debian\.org/#http://archive.debian.org/#' /etc/apt/sources.list \
    && apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/sandbox_output /tmp/sandbox_plots /tmp/npm_cache

ENV NPM_CONFIG_CACHE=/tmp/npm_cache

WORKDIR /sandbox
