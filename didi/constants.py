"""Units and exact constants. Conventions of the whole package: km, s, kg; time is TDB seconds past J2000 (2000-01-01 12:00 TDB);
axes are those of the DE ephemeris (ICRF, equatorial)."""

DAY_S = 86400.0
JULIAN_YEAR_S = 365.25 * DAY_S
AU_KM = 149597870.7                 # IAU 2012, exact
J2000_JD = 2451545.0                # Julian date of the epoch, TDB

# --- radiation pressure and shadows (phase 4)
SOLAR_FLUX_W_M2 = 1361.0          # total solar irradiance at 1 AU
C_LIGHT_M_S = 299792458.0
# mean equatorial radii [km] of the bodies that can cast a shadow (IAU 2015 / DE values)
RADIUS_KM = {"sun": 695700.0, "earth": 6378.1366, "moon": 1737.4, "mars": 3396.19, "venus": 6051.8, "mercury": 2439.4}
