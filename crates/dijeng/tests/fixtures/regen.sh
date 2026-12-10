#!/bin/sh
# Lag fjord.osm.pbf og tettsted.osm.pbf på nytt fra de håndskrevne .osm-filene (krever osmium-tool).
set -eu
cd "$(dirname "$0")"
osmium cat fjord.osm -o fjord.osm.pbf --overwrite
osmium fileinfo -e fjord.osm.pbf | grep -E "Number of (nodes|ways)"
osmium cat tettsted.osm -o tettsted.osm.pbf --overwrite
osmium fileinfo -e tettsted.osm.pbf | grep -E "Number of (nodes|ways)"
