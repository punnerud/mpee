/* The interface of libosrmc 5.3 (https://github.com/daniel-j-h/libosrmc, MIT),
 * served by MPEE: link with -lmpee instead of -losrmc and nothing else changes.
 * Its documentation applies. New programs are better off with mpee.h, which
 * has every service and option. */
#ifndef OSRMC_H_
#define OSRMC_H_

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OSRMC_API
#define OSRMC_VERSION_MAJOR 5
#define OSRMC_VERSION_MINOR 3
#define OSRMC_VERSION ((OSRMC_VERSION_MAJOR << 16) | OSRMC_VERSION_MINOR)

typedef struct osrmc_error *osrmc_error_t;
typedef struct osrmc_config *osrmc_config_t;
typedef struct osrmc_osrm *osrmc_osrm_t;
typedef struct osrmc_params *osrmc_params_t;
typedef struct osrmc_route_params *osrmc_route_params_t;
typedef struct osrmc_table_params *osrmc_table_params_t;
typedef struct osrmc_table_annotations *osrmc_table_annotations_t;
typedef struct osrmc_nearest_params *osrmc_nearest_params_t;
typedef struct osrmc_match_params *osrmc_match_params_t;
typedef struct osrmc_route_response *osrmc_route_response_t;
typedef struct osrmc_table_response *osrmc_table_response_t;
typedef void (*osrmc_waypoint_handler_t)(void *data, const char *name, float longitude, float latitude);

unsigned osrmc_get_version(void);
int osrmc_is_abi_compatible(void);

const char *osrmc_error_code(osrmc_error_t error);
const char *osrmc_error_message(osrmc_error_t error);
void osrmc_error_destruct(osrmc_error_t error);

osrmc_config_t osrmc_config_construct(const char *base_path, osrmc_error_t *error);
void osrmc_config_destruct(osrmc_config_t config);
osrmc_osrm_t osrmc_osrm_construct(osrmc_config_t config, osrmc_error_t *error);
void osrmc_osrm_destruct(osrmc_osrm_t osrm);

void osrmc_params_add_coordinate(osrmc_params_t params, float longitude, float latitude, osrmc_error_t *error);
void osrmc_params_add_coordinate_with(osrmc_params_t params, float longitude, float latitude, float radius,
                                      int bearing, int range, osrmc_error_t *error);

osrmc_route_params_t osrmc_route_params_construct(osrmc_error_t *error);
void osrmc_route_params_destruct(osrmc_route_params_t params);
void osrmc_route_params_add_steps(osrmc_route_params_t params, int on);
void osrmc_route_params_add_alternatives(osrmc_route_params_t params, int on);
osrmc_route_response_t osrmc_route(osrmc_osrm_t osrm, osrmc_route_params_t params, osrmc_error_t *error);
void osrmc_route_with(osrmc_osrm_t osrm, osrmc_route_params_t params, osrmc_waypoint_handler_t handler, void *data,
                      osrmc_error_t *error);
void osrmc_route_response_destruct(osrmc_route_response_t response);
float osrmc_route_response_distance(osrmc_route_response_t response, osrmc_error_t *error);
float osrmc_route_response_duration(osrmc_route_response_t response, osrmc_error_t *error);

osrmc_table_annotations_t osrmc_table_annotations_construct(osrmc_error_t *error);
void osrmc_table_annotations_destruct(osrmc_table_annotations_t annotations);
void osrmc_table_annotations_enable_distance(osrmc_table_annotations_t annotations, bool enable, osrmc_error_t *error);
osrmc_table_params_t osrmc_table_params_construct(osrmc_error_t *error);
void osrmc_table_params_destruct(osrmc_table_params_t params);
void osrmc_table_params_set_annotations(osrmc_table_params_t params, osrmc_table_annotations_t annotations,
                                        osrmc_error_t *error);
void osrmc_table_params_add_source(osrmc_table_params_t params, size_t index, osrmc_error_t *error);
void osrmc_table_params_add_destination(osrmc_table_params_t params, size_t index, osrmc_error_t *error);
osrmc_table_response_t osrmc_table(osrmc_osrm_t osrm, osrmc_table_params_t params, osrmc_error_t *error);
void osrmc_table_response_destruct(osrmc_table_response_t response);
/* INFINITY, and the error "NoRoute", where there is no route. */
float osrmc_table_response_duration(osrmc_table_response_t response, unsigned long from, unsigned long to,
                                    osrmc_error_t *error);
float osrmc_table_response_distance(osrmc_table_response_t response, unsigned long from, unsigned long to,
                                    osrmc_error_t *error);

osrmc_nearest_params_t osrmc_nearest_params_construct(osrmc_error_t *error);
void osrmc_nearest_params_destruct(osrmc_nearest_params_t params);
void osrmc_nearest_set_number_of_results(osrmc_nearest_params_t params, unsigned n, osrmc_error_t *error);
osrmc_match_params_t osrmc_match_params_construct(osrmc_error_t *error);
void osrmc_match_params_destruct(osrmc_match_params_t params);
void osrmc_match_params_add_timestamp(osrmc_match_params_t params, unsigned timestamp, osrmc_error_t *error);

#ifdef __cplusplus
}
#endif
#endif
