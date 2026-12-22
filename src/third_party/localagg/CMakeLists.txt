 
# Copyright (C) 2023, Inria
                                                           
# All rights reserved.
 
                                                                        
# under the terms of the LICENSE.md file.
 
                                                  
 

cmake_minimum_required(VERSION 3.20)

project(LocalAggregate LANGUAGES CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")

add_library(LocalAggregator
	src/backward.h
	src/backward.cu
	src/forward.h
	src/forward.cu
	src/auxiliary.h
	src/aggregator_impl.cu
	src/aggregator_impl.h
	src/aggregator.h
)

set_target_properties(LocalAggregator PROPERTIES CUDA_ARCHITECTURES "70;75;86")

target_include_directories(LocalAggregator PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
                                                                                                               
