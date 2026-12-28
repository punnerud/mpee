# An 18-tonne lorry, on a weekday morning.
# Build:  mpee build region.osm.pbf docs/profiles/lorry.profile
name = lorry
base = car

height = 3.8                # metres
width = 2.55
length = 12
weight = 18                 # tonnes
hgv = true                  # OSM's hgv=* and maxweight:hgv hold
at = Tu 08:00               # `:conditional` rules as they are then

top_speed = 80              # km/h, whatever the road allows
