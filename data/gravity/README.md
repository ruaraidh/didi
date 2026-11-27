# Gravity fields (PDS SHADR text format), as received

| File | Body | Notes |
|---|---|---|
| `earth_n80.tab` | Earth | EGM96-class (R = 6378.1363 km, GM = 398600.4415). Header says degree 360, the rows stop at n = m = 80. Rows run by order m, then degree n. No coefficient uncertainties. |
| `moon_l100k_n8.tab` | Moon | LP100K-class, rows cut to n <= 8 (header says 100). The first three lines (`l100k1_sha.tab`, `131 B`, `LFS`) are text copied from a web page, not data. Frame (mean Earth or principal axis) not recorded. |
| `mars_n8.tab` | Mars | Rows cut to n <= 8 (header says 75). |

Header: reference radius [km], GM [km^3/s^2], GM uncertainty, degree, order, normalisation flag (1 = fully normalised),
reference longitude, reference latitude. Rows: `n, m, C, S, sigma_C, sigma_S`. `orbprop.gravity.load_shadr` copes with all of the above.
