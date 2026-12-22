#pragma once

#include <stdint.h>

typedef int32_t gdf_size_type;
typedef uint8_t gdf_valid_type;
typedef int8_t gdf_bool8;

typedef int64_t gdf_date64;
typedef int32_t gdf_date32;
typedef int32_t gdf_category;
typedef int64_t gdf_timestamp;
typedef int32_t gdf_nvstring_category;

typedef enum {
  GDF_invalid = 0,
  GDF_INT8,
  GDF_INT16,
  GDF_INT32,
  GDF_INT64,
  GDF_FLOAT32,
  GDF_FLOAT64,
  GDF_BOOL8,
  GDF_DATE32,
  GDF_DATE64,
  GDF_TIMESTAMP,

  GDF_CATEGORY,
  GDF_STRING,
  GDF_STRING_CATEGORY,

  N_GDF_TYPES,
} gdf_dtype;

typedef enum {
  GDF_SUCCESS = 0,
  GDF_CUDA_ERROR,
  GDF_UNSUPPORTED_DTYPE,
  GDF_COLUMN_SIZE_MISMATCH,
  GDF_COLUMN_SIZE_TOO_BIG,
  GDF_DATASET_EMPTY,
  GDF_VALIDITY_MISSING,
  GDF_VALIDITY_UNSUPPORTED,

  GDF_INVALID_API_CALL,
  GDF_JOIN_DTYPE_MISMATCH,

  GDF_JOIN_TOO_MANY_COLUMNS,
  GDF_DTYPE_MISMATCH,
  GDF_UNSUPPORTED_METHOD,

  GDF_INVALID_AGGREGATOR,
  GDF_INVALID_HASH_FUNCTION,
  GDF_PARTITION_DTYPE_MISMATCH,

  GDF_HASH_TABLE_INSERT_FAILURE,
  GDF_UNSUPPORTED_JOIN_TYPE,
  GDF_C_ERROR,
  GDF_FILE_ERROR,
  GDF_MEMORYMANAGER_ERROR,
  GDF_UNDEFINED_NVTX_COLOR,
  GDF_NULL_NVTX_NAME,
  GDF_TIMESTAMP_RESOLUTION_MISMATCH,
  GDF_NOTIMPLEMENTED_ERROR,
  GDF_TABLES_SIZE_MISMATCH,

  N_GDF_ERRORS
} gdf_error;

typedef enum {
  GDF_HASH_MURMUR3 = 0,
  GDF_HASH_IDENTITY,
} gdf_hash_func;

typedef enum {
  TIME_UNIT_NONE = 0,
  TIME_UNIT_s,
  TIME_UNIT_ms,
  TIME_UNIT_us,
  TIME_UNIT_ns
} gdf_time_unit;

typedef struct {

  gdf_time_unit time_unit;
  void *category;
} gdf_dtype_extra_info;

typedef union {
  int8_t si08;
  int16_t si16;
  int32_t si32;
  int64_t si64;
  float fp32;
  double fp64;
  gdf_bool8 b08;
  gdf_date32 dt32;
  gdf_date64 dt64;
  gdf_timestamp tmst;
} gdf_data;

typedef struct {
  gdf_data data;
  gdf_dtype dtype;
  bool is_valid;
} gdf_scalar;

typedef struct gdf_column_ {
  void *data;
  gdf_valid_type *valid;

  gdf_size_type size;
  gdf_dtype dtype;
  gdf_size_type null_count;
  gdf_dtype_extra_info dtype_info;

  char *col_name;
} gdf_column;

typedef enum {
  GDF_SORT = 0,

  GDF_HASH,

  N_GDF_METHODS,
} gdf_method;

typedef enum {
  GDF_SUM = 0,
  GDF_MIN,
  GDF_MAX,
  GDF_AVG,
  GDF_COUNT,
  GDF_COUNT_DISTINCT,
  GDF_NUMBA_GENERIC_AGG_OPS,

  GDF_CUDA_GENERIC_AGG_OPS,
  N_GDF_AGG_OPS,

} gdf_agg_op;

typedef enum {
  GDF_GREEN = 0,
  GDF_BLUE,
  GDF_YELLOW,
  GDF_PURPLE,
  GDF_CYAN,
  GDF_RED,
  GDF_WHITE,
  GDF_DARK_GREEN,
  GDF_ORANGE,
  GDF_NUM_COLORS,
} gdf_color;

typedef enum {
  GDF_NULL_AS_LARGEST = 0,
  GDF_NULL_AS_SMALLEST
} gdf_null_sort_behavior;

typedef struct gdf_context_ {
  int flag_sorted;
  gdf_method flag_method;
  int flag_distinct;
  int
    flag_sort_result;
  int flag_sort_inplace;
  bool flag_groupby_include_nulls;

  gdf_null_sort_behavior flag_null_sort_behavior;

} gdf_context;

struct _OpaqueSegmentedRadixsortPlan;
typedef struct _OpaqueSegmentedRadixsortPlan gdf_segmented_radixsort_plan_type;

typedef enum { GDF_ORDER_ASC = 0, GDF_ORDER_DESC } order_by_type;
