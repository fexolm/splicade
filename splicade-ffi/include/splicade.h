#ifndef SPLICADE_H
#define SPLICADE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SplicadeQuery SplicadeQuery;
typedef struct SplicadeInputs SplicadeInputs;
typedef struct SplicadeResult SplicadeResult;

typedef struct {
    uint64_t low;
    int64_t high;
} SplicadeInt;

typedef struct {
    /* Initialize every element, including the payload for NULL rows. */
    const SplicadeInt *values;
    /* 0 denotes NULL. A null pointer means every row is valid. */
    const uint8_t *valid;
} SplicadeColumnView;

typedef enum {
    SPLICADE_BOOL = 1,
    SPLICADE_I8,
    SPLICADE_I16,
    SPLICADE_I32,
    SPLICADE_I64,
    SPLICADE_I128,
    SPLICADE_U8,
    SPLICADE_U16,
    SPLICADE_U32
} SplicadeType;

/*
 * Opaque handles belong to the caller. Each *_free accepts NULL.
 * Buffer arguments must stay valid for the duration of a call. Arrays declared
 * with a length of zero may be NULL. Mutable buffers must not alias other
 * arguments. The same handle must not be used concurrently.
 *
 * Functions returning a handle return NULL on error. Status functions return
 * 1 on success, 0 on error. An optional error output receives an owned UTF-8 C
 * string on failure and NULL on success. Release it with splicade_error_free.
 */
SplicadeQuery *splicade_query_compile(const uint8_t *plan, size_t length, char **error);
void splicade_query_free(SplicadeQuery *query);
size_t splicade_query_columns(const SplicadeQuery *query);
/* Returns zero for a null handle or unavailable column. */
int32_t splicade_query_column_type(const SplicadeQuery *query, size_t column);
size_t splicade_query_fused_kernels(const SplicadeQuery *query);
SplicadeInputs *splicade_inputs_new(const SplicadeQuery *query, char **error);
void splicade_inputs_free(SplicadeInputs *inputs);
int32_t splicade_inputs_append(SplicadeInputs *inputs, size_t source,
                               const SplicadeColumnView *columns, size_t width,
                               size_t rows, char **error);
SplicadeResult *splicade_query_execute(const SplicadeQuery *query, const SplicadeInputs *inputs,
                                      char **error);
void splicade_result_free(SplicadeResult *result);
size_t splicade_result_rows(const SplicadeResult *result);
/* For nonzero rows, both output arrays are required. */
int32_t splicade_result_read(const SplicadeResult *result, size_t column, size_t start,
                             size_t rows, SplicadeInt *values, uint8_t *valid, char **error);
void splicade_error_free(char *error);

#ifdef __cplusplus
}
#endif
#endif
