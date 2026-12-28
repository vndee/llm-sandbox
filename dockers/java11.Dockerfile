FROM openjdk:11.0.12-jdk-bullseye

# Debian 11 left LTS on 2026-08-31 and its security pool was removed from
# security.debian.org. archive.debian.org serves the same signed suites.
RUN sed -i -E 's#http://(deb|security)\.debian\.org/#http://archive.debian.org/#' /etc/apt/sources.list \
    && apt-get update && apt-get install -y \
    build-essential \
    maven \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/sandbox_output /tmp/sandbox_plots /tmp/maven_cache

ENV MAVEN_OPTS="-Dmaven.repo.local=/tmp/maven_cache"

WORKDIR /sandbox
