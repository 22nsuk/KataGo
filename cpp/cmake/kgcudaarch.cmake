# The fork's handling of the CUDA architectures and flags that the caller gives. It wraps upstream's version
# defaults in cpp/CMakeLists.txt from outside, so that those lines stay upstream's and merge cleanly.
# These are macros because they set variables of the calling scope. Call them in this order.

# Call before enable_language(CUDA), which fills in a default architecture (CMP0104). Notes whether the caller gave
# one, with -DCMAKE_CUDA_ARCHITECTURES or with CUDAARCHS on a first configure. A list that
# katago_cuda_after_version_defaults cached on an earlier configure is not the caller's.
macro(katago_cuda_before_enable_language)
  set(_katago_cuda_architectures_given FALSE)
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "${KATAGO_DEFAULT_CUDA_ARCHITECTURES}")
      set(_katago_cuda_architectures_given TRUE)
    endif()
  elseif(NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(_katago_cuda_architectures_given TRUE)
  endif()
endmacro()

# Call right before the version defaults, whose set() calls make normal variables that hide the caller's cached
# architectures and flags.
macro(katago_cuda_before_version_defaults)
  set(_katago_cuda_caller_architectures "${CMAKE_CUDA_ARCHITECTURES}")
  set(_katago_cuda_caller_flags "${CMAKE_CUDA_FLAGS}")
  set(CMAKE_CUDA_FLAGS "")
endmacro()

# Call right after the version defaults. Architectures that the caller gave replace the defaults and their flags.
# Otherwise the default flags are added to the caller's flags, so that both reach nvcc.
macro(katago_cuda_after_version_defaults)
  if(_katago_cuda_architectures_given)
    set(CMAKE_CUDA_ARCHITECTURES "${_katago_cuda_caller_architectures}")
    set(CMAKE_CUDA_FLAGS "${_katago_cuda_caller_flags}")
    message(STATUS "User-specified CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
  else()
    # Replace the default enable_language cached, so that the list stays on the next configure.
    set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures to build" FORCE)
    set(KATAGO_DEFAULT_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" CACHE INTERNAL "")
    # Without flags from the caller, the joined flags start with a space.
    string(STRIP "${_katago_cuda_caller_flags} ${CMAKE_CUDA_FLAGS}" CMAKE_CUDA_FLAGS)
  endif()
endmacro()
