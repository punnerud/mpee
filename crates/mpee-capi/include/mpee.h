/* MPEE from C: routes, tables, map matching and vehicle routing on one engine.
 *
 *     char *error = NULL, *body = NULL;
 *     mpee_t *m = mpee_open("map.osrm", NULL, &error);
 *     if (!m) { fprintf(stderr, "%s\n", error); mpee_free(error); return 1; }
 *     mpee_query(m, "/route/v1/driving/7.41,43.73;7.42,43.74?steps=true", &body, NULL);
 *     puts(body);
 *     mpee_free(body);
 *     mpee_close(m);
 *
 * Coordinates are longitude, latitude in degrees, as in OSRM. A map may be
 * used by any number of threads at once. Whatever comes out through a `char **`
 * is yours: hand it to mpee_free(). Such pointers may be NULL if unwanted.
 */
#ifndef MPEE_H
#define MPEE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mpee mpee_t;

/* As the options of osrm-routed; below zero: no limit. */
typedef struct {
    int64_t max_viaroute_size;
    int64_t max_trip_size;
    int64_t max_table_size;
    int64_t max_matching_size;
    int64_t max_nearest_size;
    int64_t max_alternatives;
    double max_matching_radius;
    double default_radius;
} mpee_limits_t;

const char *mpee_version(void);
void mpee_free(void *p);

/* Make a map from an OSM extract (.osm.pbf). `profile`: "car", "bicycle",
 * "foot" or a .profile file. 0 when done, -1 on error. */
int mpee_build(const char *pbf, const char *profile, const char *map, char **error);

/* Make one map of `n` maps that overlap or meet, such as neighbouring
 * countries. It is opened and used like any other; work within one part leaves
 * the others on disk. 0 when done, -1 on error. */
int mpee_join(const char *const *maps, size_t n, const char *map, char **error);

/* Open a map made by mpee_build, osrm-extract + osrm-contract, or `mpee build`.
 * `limits` may be NULL: then there are none. */
mpee_t *mpee_open(const char *map, const mpee_limits_t *limits, char **error);
void mpee_close(mpee_t *m);

/* Let requests describe their vehicle, `vehicle=height:4,weight:18,hgv:true`,
 * and vehicles in a plan do so in their `profile`. `pbf` is the file `map` was
 * made from; a map for each kind of vehicle, `at_most` in all, is made beside
 * it the first time it is asked for. To be called before `m` is used by more
 * than one thread. 0 when done, -1 on error. */
int mpee_vehicles(mpee_t *m, const char *map, const char *pbf, size_t at_most, char **error);

/* Ask as over HTTP: every OSRM service with all its options, and MPEE's own
 * (isochrone, geocode, reverse, crossing). Returns the HTTP status: 200 or
 * 400. The body ends in a zero byte that `length` doesn't count. */
int mpee_query(const mpee_t *m, const char *url, char **body, size_t *length);

/* Plan routes for vehicles: a VROOM problem in, a VROOM solution out.
 * `seconds`: most time to spend; 0 for the default. Status as above. */
int mpee_optimize(const mpee_t *m, const char *problem, double seconds, char **body, size_t *length);

/* Many to many, without text in between. `from` and `to` hold longitude,
 * latitude pairs; `seconds` and `metres` get n_from rows of n_to numbers,
 * INFINITY where there is no route. `metres` may be NULL. 0, or -1 on error. */
int mpee_matrix(const mpee_t *m, const double *from, size_t n_from, const double *to, size_t n_to,
                float *seconds, float *metres, char **error);

/* The same in blocks of rows [first, last), for tables too big to hold. The
 * working memory stays within `max_bytes` where at all possible. The calls
 * come one at a time, in order. */
typedef void (*mpee_rows_t)(void *data, size_t first, size_t last, const float *seconds, const float *metres);
int mpee_matrix_stream(const mpee_t *m, const double *from, size_t n_from, const double *to, size_t n_to,
                       size_t max_bytes, mpee_rows_t on_rows, void *data, char **error);

/* All `n` places against each other, compressed without loss as it is computed:
 * whole seconds, or metres if `metres` is not 0. The body is an .mtz file, as
 * `brooom --matrix-mtz` reads. 0, or -1 on error. */
int mpee_matrix_pack(const mpee_t *m, const double *places, size_t n, int metres,
                     char **body, size_t *length, char **error);

/* Read such a file (it is copied) row by row; it stays compressed in memory.
 * MPEE_UNREACHABLE where there is no way. */
#define MPEE_UNREACHABLE 1000000000
typedef struct mpee_packed mpee_packed_t;
mpee_packed_t *mpee_packed_open(const void *data, size_t length, char **error);
void mpee_packed_close(mpee_packed_t *p);
size_t mpee_packed_size(const mpee_packed_t *p);
int mpee_packed_row(const mpee_packed_t *p, size_t row, int32_t *out, char **error);

/* Time and length of the way through `n` places. 0, or -1 on error. */
int mpee_route(const mpee_t *m, const double *places, size_t n, double *seconds, double *metres, char **error);

#ifdef __cplusplus
}
#endif
#endif
