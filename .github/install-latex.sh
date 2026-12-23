#!/usr/bin/env bash
# Install LaTeX on a GitHub runner without depending on one package server.
#
# The packages are kept in the folder $1, which the workflow caches. If they are there, nothing
# is downloaded. Otherwise each attempt has a hard time limit: the package server used by
# default sometimes sends data so slowly that apt waits for ever, and apt's own limit starts
# again with every byte. An interrupted download is continued, from another server.
set -euo pipefail

folder=${1:?folder for the packages}
limit=${DOWNLOAD_LIMIT:-100} # seconds per attempt
packages=(latexmk lmodern texlive-latex-extra texlive-fonts-recommended texlive-science
    texlive-pictures)
export DEBIAN_FRONTEND=noninteractive

install_stored() {
    compgen -G "$folder/*.deb" > /dev/null || return 1
    sudo -E dpkg --install "$folder"/*.deb > "$folder/install.log" 2>&1 && return 0
    tail -n 20 "$folder/install.log"
    return 1
}

if install_stored; then
    echo "LaTeX installed from the stored packages"
    exit 0
fi

mkdir -p "$folder/partial"
for attempt in 1 2 3 4; do
    echo "Download, attempt $attempt"
    if sudo timeout --kill-after=5 "$limit" apt-get update -q &&
        sudo timeout --kill-after=5 "$limit" apt-get install -q -y --no-install-recommends \
            --download-only -o Dir::Cache::archives="$(realpath "$folder")" "${packages[@]}"; then
        install_stored
        sudo chown -R "$(id -u)" "$folder"
        rm -rf "$folder/partial" "$folder/lock"
        echo "LaTeX downloaded and installed"
        exit 0
    fi
    echo "Attempt $attempt failed or took longer than $limit s; using the main Ubuntu server"
    sudo find /etc/apt -type f \( -name '*.list' -o -name '*.sources' -o -name '*mirrors*' \) \
        -exec sed -i -E 's#https?://[a-z0-9.-]*azure[a-z0-9.-]*/#http://archive.ubuntu.com/#g' {} +
done
echo "LaTeX could not be downloaded"
exit 1
