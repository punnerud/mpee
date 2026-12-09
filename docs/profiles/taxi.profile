# Taxi-profil for Taxi Mix: bil med ferjer, adgangsregler og taxi i kollektivfelt.
#
# Bygg kartet med den:
#   mpee build norway-latest.osm.pbf docs/profiles/taxi.profile
# (kartet havner ved siden av PBF-en som <kart>.taxi.pp/.ch/.names/.addr,
#  pluss sidefilene .ferry, .restrict og .meta)
#
# Innstillingene under er nye i MPEE 0.5.0 (explicit_or_classified i 0.5.1). Uten dem oppfører en profil seg
# som før, så den innebygde car-profilen og andre profiler er uendret.
name = taxi
base = car

# Ferjer (route=ferry): off | explicit | explicit_or_classified | include_untagged.
# explicit = bare ferjer merket motor_vehicle=yes eller motorcar=yes (eller permissive).
# explicit_or_classified = explicit pluss umerkede ferjer med bilferjehint
# (ferry=<veiklasse>, hgv=yes/designated, motorcycle=yes, charge:motor*/charge:car*,
# capacity:cars/capacity:motorcar). Eksplisitt nei og umerkede passasjerruter er fortsatt ute.
ferry = explicit_or_classified
ferry_speed = 17            # km/t når ferja mangler duration=* (median for norske bilferjer)
ferry_wait = 600            # s fast ventekostnad per overfart, bare for rutevalg

# Adgangsregler: access=private/no utelates (eller får faktor med
# access_private = destination); destination/delivery/customers får faktoren.
access = strict
access_private = drop
destination_factor = 5      # faktor på kjøretiden, bare for rutevalg

# Taxi kan kjøre der taxi=yes eller psv=yes er satt, selv om motor_vehicle=no.
psv_taxi = yes
