# The larger roads only: small enough for a whole continent, or all of them.
# Joined with a full map of where you drive (`mpee join`), it takes you to the
# rest of the world.
#
#   mpee build africa-latest.osm.pbf docs/profiles/main_roads.profile
base = car
ferry_access = true         # but keep the small roads that lead to a quay
addresses = false
longest_detour = 60         # seconds; one would turn on a side road
block tertiary
block tertiary_link
block unclassified
block residential
block living_street
block service
block road
block track
