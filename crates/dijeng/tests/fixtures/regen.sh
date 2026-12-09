#!/bin/sh
# Lag fjord.osm.pbf på nytt fra den håndskrevne fjord.osm (krever osmium-tool).
set -eu
cd "$(dirname "$0")"
osmium cat fjord.osm -o fjord.osm.pbf --overwrite
osmium fileinfo -e fjord.osm.pbf | grep -E "Number of (nodes|ways)"
