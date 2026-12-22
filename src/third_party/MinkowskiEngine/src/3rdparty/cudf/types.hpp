/*
 * Copyright (c) 2018-2019, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#ifdef __CUDACC__
#define CUDA_HOST_DEVICE_CALLABLE __host__ __device__ inline
#define CUDA_DEVICE_CALLABLE __device__ inline
#else
#define CUDA_HOST_DEVICE_CALLABLE inline
#define CUDA_DEVICE_CALLABLE inline
#endif

#include <cstddef>
#include <cstdint>

using cudaStream_t = struct CUstream_st*;

namespace bit_mask {
using bit_mask_t = uint32_t;
}

namespace cudf {

struct table;
class column;
class column_view;
class mutable_column_view;
class string_view;

class scalar;
template <typename T>
class numeric_scalar;
class string_scalar;
template <typename T>
class timestamp_scalar;

template <typename T>
class numeric_scalar_device_view;
class string_scalar_device_view;
template <typename T>
class timestamp_scalar_device_view;

namespace experimental {
class table;
}
class table_view;
class mutable_table_view;

using size_type    = int32_t;
using bitmask_type = uint32_t;
using valid_type   = uint8_t;

static constexpr size_type UNKNOWN_NULL_COUNT{-1};

enum class order : bool {
  ASCENDING,
  DESCENDING
};

enum class null_policy : bool {
  EXCLUDE,
  INCLUDE
};

enum class nan_policy : bool {
  NAN_IS_NULL,
  NAN_IS_VALID
};

enum class null_equality : bool {
  EQUAL,
  UNEQUAL
};

enum class null_order : bool {
  AFTER,
  BEFORE
};

enum class sorted : bool { NO, YES };

struct order_info {
  sorted is_sorted;
  order ordering;
  null_order null_ordering;
};

enum class mask_state : int32_t {
  UNALLOCATED,
  UNINITIALIZED,
  ALL_VALID,
  ALL_NULL
};

namespace experimental {

enum class interpolation : int32_t {
  LINEAR,
  LOWER,
  HIGHER,
  MIDPOINT,
  NEAREST
};

}

enum type_id {
  EMPTY = 0,
  INT8,
  INT16,
  INT32,
  INT64,
  FLOAT32,
  FLOAT64,
  BOOL8,
  TIMESTAMP_DAYS,
  TIMESTAMP_SECONDS,
  TIMESTAMP_MILLISECONDS,
  TIMESTAMP_MICROSECONDS,
  TIMESTAMP_NANOSECONDS,
  DICTIONARY32,
  STRING,

  NUM_TYPE_IDS
};

class data_type {
 public:
  data_type()                 = default;
  ~data_type()                = default;
  data_type(data_type const&) = default;
  data_type(data_type&&)      = default;
  data_type& operator=(data_type const&) = default;
  data_type& operator=(data_type&&) = default;

  explicit constexpr data_type(type_id id) : _id{id} {}

  CUDA_HOST_DEVICE_CALLABLE type_id id() const noexcept { return _id; }

 private:
  type_id _id{EMPTY};

};

inline bool operator==(data_type const& lhs, data_type const& rhs) { return lhs.id() == rhs.id(); }

std::size_t size_of(data_type t);

}
