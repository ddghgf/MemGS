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

#ifndef DEVICE_ATOMICS_CUH
#define DEVICE_ATOMICS_CUH

#include <cudf/utilities/legacy/wrapper_types.hpp>
#include <cudf/detail/utilities/device_operators.cuh>
#include <type_traits>

namespace cudf {
namespace detail {

#define errmsg_cast "`long long int` has different size to `int64_t`"

template <typename T_output, typename T_input>
__forceinline__ __device__ T_output type_reinterpret(T_input value)
{
  static_assert(sizeof(T_output) == sizeof(T_input), "type_reinterpret for different size");
  return *(reinterpret_cast<T_output*>(&value));
}

template <typename T, typename Op, size_t N = sizeof(T)>
struct genericAtomicOperationImpl;

template <typename T, typename Op>
struct genericAtomicOperationImpl<T, Op, 1> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, Op op)
  {
    using T_int = unsigned int;

    T_int* address_uint32 = reinterpret_cast<T_int*>(addr - (reinterpret_cast<size_t>(addr) & 3));
    T_int shift           = ((reinterpret_cast<size_t>(addr) & 3) * 8);

    T_int old = *address_uint32;
    T_int assumed;

    do {
      assumed                = old;
      T target_value         = T((old >> shift) & 0xff);
      uint8_t updating_value = type_reinterpret<uint8_t, T>(op(target_value, update_value));
      T_int new_value        = (old & ~(0x000000ff << shift)) | (T_int(updating_value) << shift);
      old                    = atomicCAS(address_uint32, assumed, new_value);
    } while (assumed != old);

    return T((old >> shift) & 0xff);
  }
};

template <typename T, typename Op>
struct genericAtomicOperationImpl<T, Op, 2> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, Op op)
  {
    using T_int      = unsigned int;
    bool is_32_align = (reinterpret_cast<size_t>(addr) & 2) ? false : true;
    T_int* address_uint32 =
      reinterpret_cast<T_int*>(reinterpret_cast<size_t>(addr) - (is_32_align ? 0 : 2));

    T_int old = *address_uint32;
    T_int assumed;

    do {
      assumed                 = old;
      T target_value          = (is_32_align) ? T(old & 0xffff) : T(old >> 16);
      uint16_t updating_value = type_reinterpret<uint16_t, T>(op(target_value, update_value));

      T_int new_value = (is_32_align) ? (old & 0xffff0000) | updating_value
                                      : (old & 0xffff) | (T_int(updating_value) << 16);
      old = atomicCAS(address_uint32, assumed, new_value);
    } while (assumed != old);

    return (is_32_align) ? T(old & 0xffff) : T(old >> 16);
    ;
  }
};

template <typename T, typename Op>
struct genericAtomicOperationImpl<T, Op, 4> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, Op op)
  {
    using T_int = unsigned int;

    T old_value = *addr;
    T assumed{old_value};

    do {
      assumed           = old_value;
      const T new_value = op(old_value, update_value);

      T_int ret = atomicCAS(reinterpret_cast<T_int*>(addr),
                            type_reinterpret<T_int, T>(assumed),
                            type_reinterpret<T_int, T>(new_value));
      old_value = type_reinterpret<T, T_int>(ret);

    } while (assumed != old_value);

    return old_value;
  }
};

template <typename T, typename Op>
struct genericAtomicOperationImpl<T, Op, 8> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, Op op)
  {
    using T_int = unsigned long long int;
    static_assert(sizeof(T) == sizeof(T_int), errmsg_cast);

    T old_value = *addr;
    T assumed{old_value};

    do {
      assumed           = old_value;
      const T new_value = op(old_value, update_value);

      T_int ret = atomicCAS(reinterpret_cast<T_int*>(addr),
                            type_reinterpret<T_int, T>(assumed),
                            type_reinterpret<T_int, T>(new_value));
      old_value = type_reinterpret<T, T_int>(ret);

    } while (assumed != old_value);

    return old_value;
  }
};

template <>
struct genericAtomicOperationImpl<float, DeviceSum, 4> {
  using T = float;
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceSum op)
  {
    return atomicAdd(addr, update_value);
  }
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)

template <>
struct genericAtomicOperationImpl<double, DeviceSum, 8> {
  using T = double;
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceSum op)
  {
    return atomicAdd(addr, update_value);
  }
};
#endif

template <>
struct genericAtomicOperationImpl<int32_t, DeviceSum, 4> {
  using T = int32_t;
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceSum op)
  {
    return atomicAdd(addr, update_value);
  }
};

template <>
struct genericAtomicOperationImpl<int64_t, DeviceSum, 8> {
  using T = int64_t;
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceSum op)
  {
    using T_int = unsigned long long int;
    static_assert(sizeof(T) == sizeof(T_int), errmsg_cast);
    T ret = atomicAdd(reinterpret_cast<T_int*>(addr), type_reinterpret<T_int, T>(update_value));
    return ret;
  }
};

template <>
struct genericAtomicOperationImpl<int32_t, DeviceMin, 4> {
  using T = int32_t;
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceMin op)
  {
    return atomicMin(addr, update_value);
  }
};

template <>
struct genericAtomicOperationImpl<int32_t, DeviceMax, 4> {
  using T = int32_t;
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceMax op)
  {
    return atomicMax(addr, update_value);
  }
};

template <typename T>
struct genericAtomicOperationImpl<T, DeviceAnd, 4> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceAnd op)
  {
    return atomicAnd(addr, update_value);
  }
};

template <typename T>
struct genericAtomicOperationImpl<T, DeviceAnd, 8> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceAnd op)
  {
    using T_int = long long int;
    static_assert(sizeof(T) == sizeof(T_int), errmsg_cast);
    T ret = atomicAnd(reinterpret_cast<T_int*>(addr), type_reinterpret<T_int, T>(update_value));
    return ret;
  }
};

template <typename T>
struct genericAtomicOperationImpl<T, DeviceOr, 4> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceOr op)
  {
    return atomicOr(addr, update_value);
  }
};

template <typename T>
struct genericAtomicOperationImpl<T, DeviceOr, 8> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceOr op)
  {
    using T_int = long long int;
    static_assert(sizeof(T) == sizeof(T_int), errmsg_cast);
    T ret = atomicOr(reinterpret_cast<T_int*>(addr), type_reinterpret<T_int, T>(update_value));
    return ret;
  }
};

template <typename T>
struct genericAtomicOperationImpl<T, DeviceXor, 4> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceXor op)
  {
    return atomicXor(addr, update_value);
  }
};

template <typename T>
struct genericAtomicOperationImpl<T, DeviceXor, 8> {
  __forceinline__ __device__ T operator()(T* addr, T const& update_value, DeviceXor op)
  {
    using T_int = long long int;
    static_assert(sizeof(T) == sizeof(T_int), errmsg_cast);
    T ret = atomicXor(reinterpret_cast<T_int*>(addr), type_reinterpret<T_int, T>(update_value));
    return ret;
  }
};

template <typename T, size_t N = sizeof(T)>
struct typesAtomicCASImpl;

template <typename T>
struct typesAtomicCASImpl<T, 1> {
  __forceinline__ __device__ T operator()(T* addr, T const& compare, T const& update_value)
  {
    using T_int = unsigned int;

    T_int shift           = ((reinterpret_cast<size_t>(addr) & 3) * 8);
    T_int* address_uint32 = reinterpret_cast<T_int*>(addr - (reinterpret_cast<size_t>(addr) & 3));

    T_int old = *address_uint32;
    T_int assumed;
    T target_value;
    uint8_t u_val = type_reinterpret<uint8_t, T>(update_value);

    do {
      assumed      = old;
      target_value = T((old >> shift) & 0xff);

      if (target_value != compare) break;

      T_int new_value = (old & ~(0x000000ff << shift)) | (T_int(u_val) << shift);
      old             = atomicCAS(address_uint32, assumed, new_value);
    } while (assumed != old);

    return target_value;
  }
};

template <typename T>
struct typesAtomicCASImpl<T, 2> {
  __forceinline__ __device__ T operator()(T* addr, T const& compare, T const& update_value)
  {
    using T_int = unsigned int;

    bool is_32_align = (reinterpret_cast<size_t>(addr) & 2) ? false : true;
    T_int* address_uint32 =
      reinterpret_cast<T_int*>(reinterpret_cast<size_t>(addr) - (is_32_align ? 0 : 2));

    T_int old = *address_uint32;
    T_int assumed;
    T target_value;
    uint16_t u_val = type_reinterpret<uint16_t, T>(update_value);

    do {
      assumed      = old;
      target_value = (is_32_align) ? T(old & 0xffff) : T(old >> 16);
      if (target_value != compare) break;

      T_int new_value =
        (is_32_align) ? (old & 0xffff0000) | u_val : (old & 0xffff) | (T_int(u_val) << 16);
      old = atomicCAS(address_uint32, assumed, new_value);
    } while (assumed != old);

    return target_value;
  }
};

template <typename T>
struct typesAtomicCASImpl<T, 4> {
  __forceinline__ __device__ T operator()(T* addr, T const& compare, T const& update_value)
  {
    using T_int = unsigned int;

    T_int ret = atomicCAS(reinterpret_cast<T_int*>(addr),
                          type_reinterpret<T_int, T>(compare),
                          type_reinterpret<T_int, T>(update_value));

    return type_reinterpret<T, T_int>(ret);
  }
};

template <typename T>
struct typesAtomicCASImpl<T, 8> {
  __forceinline__ __device__ T operator()(T* addr, T const& compare, T const& update_value)
  {
    using T_int = unsigned long long int;
    static_assert(sizeof(T) == sizeof(T_int), errmsg_cast);

    T_int ret = atomicCAS(reinterpret_cast<T_int*>(addr),
                          type_reinterpret<T_int, T>(compare),
                          type_reinterpret<T_int, T>(update_value));

    return type_reinterpret<T, T_int>(ret);
  }
};

}

template <typename T, typename BinaryOp>
typename std::enable_if_t<std::is_arithmetic<T>::value, T> __forceinline__ __device__
genericAtomicOperation(T* address, T const& update_value, BinaryOp op)
{
  using T_int = cudf::detail::unwrapped_type_t<T>;

  auto fun = cudf::detail::genericAtomicOperationImpl<T_int, BinaryOp>{};
  return T(fun(reinterpret_cast<T_int*>(address), cudf::detail::unwrap(update_value), op));
}

template <typename BinaryOp>
__forceinline__ __device__ bool genericAtomicOperation(bool* address,
                                                       bool const& update_value,
                                                       BinaryOp op)
{
  using T = bool;

  auto fun = cudf::detail::genericAtomicOperationImpl<T, BinaryOp>{};
  return T(fun(address, update_value, op));
}

}

template <typename T>
__forceinline__ __device__ T atomicAdd(T* address, T val)
{
  return cudf::genericAtomicOperation(address, val, cudf::DeviceSum{});
}

template <typename T>
__forceinline__ __device__ T atomicMin(T* address, T val)
{
  return cudf::genericAtomicOperation(address, val, cudf::DeviceMin{});
}

template <typename T>
__forceinline__ __device__ T atomicMax(T* address, T val)
{
  return cudf::genericAtomicOperation(address, val, cudf::DeviceMax{});
}

template <typename T>
__forceinline__ __device__ T atomicCAS(T* address, T compare, T val)
{
  return cudf::detail::typesAtomicCASImpl<T>()(address, compare, val);
}

template <typename T, typename std::enable_if_t<std::is_integral<T>::value, T>* = nullptr>
__forceinline__ __device__ T atomicAnd(T* address, T val)
{
  return cudf::genericAtomicOperation(address, val, cudf::DeviceAnd{});
}

template <typename T, typename std::enable_if_t<std::is_integral<T>::value, T>* = nullptr>
__forceinline__ __device__ T atomicOr(T* address, T val)
{
  return cudf::genericAtomicOperation(address, val, cudf::DeviceOr{});
}

template <typename T, typename std::enable_if_t<std::is_integral<T>::value, T>* = nullptr>
__forceinline__ __device__ T atomicXor(T* address, T val)
{
  return cudf::genericAtomicOperation(address, val, cudf::DeviceXor{});
}

#endif
