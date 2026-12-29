/* Uses both headers; exits with 0 when they agree with each other.
 *   cc smoke.c -I../include -L<target>/release -lmpee -o smoke && ./smoke map.osrm [map.osm.pbf] */
#include "mpee.h"
#include "osrmc.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(ok) do { if (!(ok)) { fprintf(stderr, "failed: %s, line %d\n", #ok, __LINE__); return 1; } } while (0)

static void rows(void *data, size_t first, size_t last, const float *secs, const float *metres) {
    (void)metres;
    memcpy((float *)data + first * 3, secs, (last - first) * 3 * sizeof(float));
}
static void waypoint(void *data, const char *name, float lon, float lat) {
    (void)name;
    *(int *)data += lon > 7 && lat > 43;
}

int main(int argc, char **argv) {
    CHECK(argc == 2 || argc == 3);
    const double at[] = {7.41337, 43.72956, 7.41546, 43.73077, 7.41862, 43.73216};
    char *error = NULL, *body = NULL;
    CHECK(mpee_open("/no/such/map", NULL, &error) == NULL && error);
    mpee_free(error);
    error = NULL;
    mpee_t *m = mpee_open(argv[1], NULL, &error);
    if (error) fprintf(stderr, "%s\n", error);
    CHECK(m);

    size_t n;
    CHECK(mpee_query(m, "/route/v1/driving/7.41337,43.72956;7.41546,43.73077", &body, &n) == 200);
    CHECK(strlen(body) == n && strstr(body, "\"code\":\"Ok\""));
    mpee_free(body);
    CHECK(mpee_query(m, "/nonsense", &body, NULL) == 400);
    mpee_free(body);

    float secs[9], metres[9], streamed[9];
    CHECK(mpee_matrix(m, at, 3, at, 3, secs, metres, NULL) == 0);
    CHECK(mpee_matrix_stream(m, at, 3, at, 3, 1 << 20, rows, streamed, NULL) == 0);
    CHECK(!memcmp(secs, streamed, sizeof secs));
    for (int metric = 0; metric < 2; metric++) {
        CHECK(mpee_matrix_pack(m, at, 3, metric, &body, &n, NULL) == 0);
        mpee_packed_t *packed = mpee_packed_open(body, n, NULL);
        CHECK(packed && mpee_packed_size(packed) == 3);
        for (int i = 0; i < 3; i++) {
            int32_t row[3];
            CHECK(mpee_packed_row(packed, i, row, NULL) == 0);
            for (int j = 0; j < 3; j++) CHECK(fabs(row[j] - (metric ? metres : secs)[3 * i + j]) <= 0.5);
        }
        CHECK(mpee_packed_row(packed, 3, (int32_t *)secs, NULL) == -1);
        mpee_packed_close(packed);
        mpee_free(body);
    }
    CHECK(mpee_packed_open("nonsense", 8, NULL) == NULL);
    double t, d;
    CHECK(mpee_route(m, at, 2, &t, &d, NULL) == 0);
    CHECK(fabs(t - secs[1]) < 0.01 && fabs(d - metres[1]) < 0.1);

    CHECK(mpee_optimize(m, "{\"vehicles\":[{\"id\":1,\"start\":[7.41337,43.72956],\"end\":[7.41337,43.72956]}],"
                           "\"jobs\":[{\"id\":7,\"location\":[7.41546,43.73077]},{\"id\":8,\"location\":[7.41862,43.73216]}]}",
                        1, &body, NULL) == 200);
    CHECK(strstr(body, "\"unassigned\":[]") || strstr(body, "\"unassigned\":0"));
    mpee_free(body);

    /* Vehicles described in the request need the file the map was made from. */
    const char *there = "/table/v1/driving/7.41337,43.72956;7.41546,43.73077?vehicle=top_speed:10";
    CHECK(mpee_query(m, there, &body, NULL) == 400);
    mpee_free(body);
    CHECK(mpee_vehicles(m, argv[1], "/no/such/file", 2, &error) == -1 && error);
    mpee_free(error);
    error = NULL;
    if (argc == 3) {
        CHECK(mpee_vehicles(m, argv[1], argv[2], 2, &error) == 0);
        CHECK(mpee_query(m, there, &body, NULL) == 200 && strstr(body, "\"code\":\"Ok\""));
        mpee_free(body);
    }
    mpee_close(m);

    /* A map joined with itself is that map. */
    char both[4096];
    const char *maps[] = {argv[1], argv[1]};
    CHECK(snprintf(both, sizeof both, "%s.both", argv[1]) < (int)sizeof both);
    CHECK(mpee_join(maps, 1, both, &error) == -1 && error);
    mpee_free(error);
    CHECK(mpee_join(maps, 2, both, NULL) == 0);
    double t2, d2;
    m = mpee_open(both, NULL, NULL);
    CHECK(m && mpee_route(m, at, 2, &t2, &d2, NULL) == 0);
    CHECK(fabs(t2 - t) < 0.01 && fabs(d2 - d) < 0.1);
    mpee_close(m);

    osrmc_error_t e = NULL;
    osrmc_config_t config = osrmc_config_construct(argv[1], &e);
    osrmc_osrm_t osrm = osrmc_osrm_construct(config, &e);
    CHECK(osrm && !e);
    osrmc_route_params_t route = osrmc_route_params_construct(&e);
    osrmc_params_add_coordinate((osrmc_params_t)route, at[0], at[1], &e);
    CHECK(osrmc_route(osrm, route, &e) == NULL && e && *osrmc_error_code(e));
    osrmc_error_destruct(e);
    e = NULL;
    osrmc_params_add_coordinate((osrmc_params_t)route, at[2], at[3], &e);
    osrmc_route_response_t r = osrmc_route(osrm, route, &e);
    CHECK(r && fabs(osrmc_route_response_duration(r, &e) - t) < 0.2);
    CHECK(fabs(osrmc_route_response_distance(r, &e) - d) < 1);
    int seen = 0;
    osrmc_route_with(osrm, route, waypoint, &seen, &e);
    CHECK(seen == 2);
    osrmc_route_response_destruct(r);
    osrmc_route_params_destruct(route);

    osrmc_table_params_t table = osrmc_table_params_construct(&e);
    for (int i = 0; i < 3; i++) osrmc_params_add_coordinate((osrmc_params_t)table, at[2 * i], at[2 * i + 1], &e);
    osrmc_table_params_add_source(table, 0, &e);
    osrmc_table_response_t cells = osrmc_table(osrm, table, &e);
    CHECK(cells && fabs(osrmc_table_response_duration(cells, 0, 2, &e) - secs[2]) < 0.2 && !e);
    CHECK(isinf(osrmc_table_response_distance(cells, 0, 2, &e)) && !strcmp(osrmc_error_code(e), "NoTable"));
    osrmc_error_destruct(e);
    osrmc_table_response_destruct(cells);
    osrmc_table_params_destruct(table);
    osrmc_osrm_destruct(osrm);
    osrmc_config_destruct(config);
    puts("ok");
    return 0;
}
