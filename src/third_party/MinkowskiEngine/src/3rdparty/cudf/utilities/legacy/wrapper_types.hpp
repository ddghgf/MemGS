/*
 * Copyright (c) 2019, NVIDIA CORPORATION.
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
#ifndef GDF_CPPTYPES_H
#define GDF_CPPTYPES_H

#include <cudf/types.h>
#include <cudf/types.hpp>

#include <cuda_runtime.h>

#include <iosfwd>
#include <limits>
#include <type_traits>

namespace cudf {
namespace detail {

template <typename T, gdf_dtype type_id>
struct wrapper {
  static constexpr gdf_dtype corresponding_column_type{type_id};
  using value_type = T;
  value_type value;

  template <gdf_dtype dtype = type_id, std::enable_if_t<(dtype != GDF_BOOL8)> * = nullptr>
  CUDA_HOST_DEVICE_CALLABLE constexpr explicit wrapper(value_type v) : value{v}
  {
  }

  template <typename from_type,
            gdf_dtype dtype                          = type_id,
            std::enable_if_t<(dtype == GDF_BOOL8)> * = nullptr>
  CUDA_HOST_DEVICE_CALLABLE constexpr explicit wrapper(from_type v) : value{static_cast<bool>(v)}
  {
  }

  template <gdf_dtype dtype = type_id, std::enable_if_t<(dtype != GDF_BOOL8)> * = nullptr>
  CUDA_HOST_DEVICE_CALLABLE explicit operator value_type() const
  {
    return this->value;
  }

  template <gdf_dtype dtype = type_id, std::enable_if_t<(dtype == GDF_BOOL8)> * = nullptr>
  CUDA_HOST_DEVICE_CALLABLE explicit operator value_type() const
  {
    return static_cast<value_type>(static_cast<bool>(this->value));
  }

  template <typename T_out,
            gdf_dtype dtype                      = type_id,
            typename std::enable_if<(dtype == GDF_BOOL8) && std::is_arithmetic<T_out>::value,
                                    int>::type * = nullptr>
  CUDA_HOST_DEVICE_CALLABLE explicit operator T_out() const
  {

    return static_cast<T_out>(static_cast<bool>(this->value));
  }

  wrapper(wrapper const &w) = default;

  wrapper() = default;
};

template <typename T, gdf_dtype type_id>
std::ostream &operator<<(std::ostream &os, wrapper<T, type_id> const &w)
{
  return os << w.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE bool operator==(wrapper<T, type_id> const &lhs,
                                          wrapper<T, type_id> const &rhs)
{
  return lhs.value == rhs.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE bool operator!=(wrapper<T, type_id> const &lhs,
                                          wrapper<T, type_id> const &rhs)
{
  return lhs.value != rhs.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE bool operator<=(wrapper<T, type_id> const &lhs,
                                          wrapper<T, type_id> const &rhs)
{
  return lhs.value <= rhs.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE bool operator>=(wrapper<T, type_id> const &lhs,
                                          wrapper<T, type_id> const &rhs)
{
  return lhs.value >= rhs.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE bool operator<(wrapper<T, type_id> const &lhs,
                                         wrapper<T, type_id> const &rhs)
{
  return lhs.value < rhs.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE bool operator>(wrapper<T, type_id> const &lhs,
                                         wrapper<T, type_id> const &rhs)
{
  return lhs.value > rhs.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> &operator+=(wrapper<T, type_id> &lhs,
                                                          wrapper<T, type_id> const &rhs)
{
  lhs.value += rhs.value;
  return lhs;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> &operator-=(wrapper<T, type_id> &lhs,
                                                          wrapper<T, type_id> const &rhs)
{
  lhs.value -= rhs.value;
  return lhs;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> &operator*=(wrapper<T, type_id> &lhs,
                                                          wrapper<T, type_id> const &rhs)
{
  lhs.value *= rhs.value;
  return lhs;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> &operator/=(wrapper<T, type_id> &lhs,
                                                          wrapper<T, type_id> const &rhs)
{
  lhs.value /= rhs.value;
  return lhs;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> operator+(wrapper<T, type_id> const &lhs,
                                                        wrapper<T, type_id> const &rhs)
{
  return wrapper<T, type_id>{static_cast<T>(lhs.value + rhs.value)};
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> operator-(wrapper<T, type_id> const &lhs,
                                                        wrapper<T, type_id> const &rhs)
{
  return wrapper<T, type_id>{static_cast<T>(lhs.value - rhs.value)};
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> operator*(wrapper<T, type_id> const &lhs,
                                                        wrapper<T, type_id> const &rhs)
{
  return wrapper<T, type_id>{static_cast<T>(lhs.value * rhs.value)};
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE wrapper<T, type_id> operator/(wrapper<T, type_id> const &lhs,
                                                        wrapper<T, type_id> const &rhs)
{
  return wrapper<T, type_id>{static_cast<T>(lhs.value / rhs.value)};
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE typename wrapper<T, type_id>::value_type &unwrap(
  wrapper<T, type_id> &wrapped)
{
  return wrapped.value;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE typename wrapper<T, type_id>::value_type const &unwrap(
  wrapper<T, type_id> const &wrapped)
{
  return wrapped.value;
}

template <typename T>
CUDA_HOST_DEVICE_CALLABLE
  typename std::enable_if_t<std::is_fundamental<typename std::decay<T>::type>::value, T>
    &unwrap(T &value)
{
  return value;
}

template <typename T>
CUDA_HOST_DEVICE_CALLABLE
  typename std::enable_if_t<std::is_fundamental<typename std::decay<T>::type>::value, T> const &
  unwrap(T const &value)
{
  return value;
}

template <typename T>
struct unwrapped_type {
  using type = std::decay_t<decltype(unwrap(std::declval<T &>()))>;
};

template <typename T>
using unwrapped_type_t = typename unwrapped_type<T>::type;

}

using category          = detail::wrapper<int32_t, GDF_CATEGORY>;
using nvstring_category = detail::wrapper<int32_t, GDF_STRING_CATEGORY>;
using timestamp         = detail::wrapper<int64_t, GDF_TIMESTAMP>;
using date32            = detail::wrapper<int32_t, GDF_DATE32>;
using date64            = detail::wrapper<int64_t, GDF_DATE64>;
using bool8             = detail::wrapper<int8_t, GDF_BOOL8>;

#ifdef __CUDA_ARCH__
__device__ __constant__ static bool8 true_v{bool8::value_type{1}};
__device__ __constant__ static bool8 false_v{bool8::value_type{0}};
#else
static constexpr bool8 true_v{bool8::value_type{1}};
static constexpr bool8 false_v{bool8::value_type{0}};
#endif

namespace detail {

CUDA_HOST_DEVICE_CALLABLE
bool operator==(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<bool>(lhs) == static_cast<bool>(rhs);
}

CUDA_HOST_DEVICE_CALLABLE
bool operator!=(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<bool>(lhs) != static_cast<bool>(rhs);
}

CUDA_HOST_DEVICE_CALLABLE
bool operator<=(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<bool>(lhs) <= static_cast<bool>(rhs);
}

CUDA_HOST_DEVICE_CALLABLE
bool operator>=(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<bool>(lhs) >= static_cast<bool>(rhs);
}

CUDA_HOST_DEVICE_CALLABLE
bool operator<(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<bool>(lhs) < static_cast<bool>(rhs);
}

CUDA_HOST_DEVICE_CALLABLE
bool operator>(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<bool>(lhs) > static_cast<bool>(rhs);
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 operator+(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<cudf::bool8>(static_cast<bool>(lhs) + static_cast<bool>(rhs));
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 operator-(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<cudf::bool8>(static_cast<bool>(lhs) - static_cast<bool>(rhs));
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 operator*(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<cudf::bool8>(static_cast<bool>(lhs) * static_cast<bool>(rhs));
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 operator/(cudf::bool8 const &lhs, cudf::bool8 const &rhs)
{
  return static_cast<cudf::bool8>(static_cast<bool>(lhs) / static_cast<bool>(rhs));
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 &operator+=(cudf::bool8 &lhs, cudf::bool8 const &rhs)
{
  lhs = lhs + rhs;
  return lhs;
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 &operator-=(cudf::bool8 &lhs, cudf::bool8 const &rhs)
{
  lhs = lhs - rhs;
  return lhs;
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 &operator*=(cudf::bool8 &lhs, cudf::bool8 const &rhs)
{
  lhs = lhs * rhs;
  return lhs;
}

CUDA_HOST_DEVICE_CALLABLE
cudf::bool8 &operator/=(cudf::bool8 &lhs, cudf::bool8 const &rhs)
{
  lhs = lhs / rhs;
  return lhs;
}

template <typename T, gdf_dtype type_id>
CUDA_HOST_DEVICE_CALLABLE cudf::bool8 operator!(wrapper<T, type_id> const &me)
{
  return static_cast<cudf::bool8>(!static_cast<bool>(me.value));
}

}

}

namespace std {

template <typename T, gdf_dtype type_id>
struct numeric_limits<cudf::detail::wrapper<T, type_id>> {
  using wrapper_t = cudf::detail::wrapper<T, type_id>;

  static constexpr wrapper_t max() noexcept { return wrapper_t{std::numeric_limits<T>::max()}; }

  static constexpr wrapper_t lowest() noexcept
  {
    return wrapper_t{std::numeric_limits<T>::lowest()};
  }

  static constexpr wrapper_t min() noexcept { return wrapper_t{std::numeric_limits<T>::min()}; }
};

template <>
struct numeric_limits<cudf::bool8> {
  static constexpr cudf::bool8 max() noexcept
  {

    return cudf::bool8{true};
  }

  static constexpr cudf::bool8 lowest() noexcept { return cudf::bool8{false}; }

  static constexpr cudf::bool8 min() noexcept { return cudf::bool8{false}; }
};

}

#endif
