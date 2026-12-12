################################################################################
# catch2

find_package(Catch2 QUIET)
if(NOT catch2_FOUND)
  FetchContent_Declare(catch2
    GIT_REPOSITORY "https://github.com/catchorg/Catch2"
    GIT_TAG "v3.7.1"
    GIT_SHALLOW ON
    GIT_PROGRESS ON
    OVERRIDE_FIND_PACKAGE
  )
  FetchContent_MakeAvailable(catch2)
  find_package(Catch2 REQUIRED)
endif()


option("SanitizerTests" "Enable address sanitizer in tests" ON)

################################################################################

#
# storage test
#
if(${CUDA_ENABLED})
    # TODO: adapt
    #cuda_add_executable(storage storage.cu ../src/generic/utility.cu ../src/generic/kernels.cu)
    #cuda_add_cublas_to_target(storage)
else()
    add_executable(storage storage.cpp)
    target_link_libraries(storage Ensign::Ensign Catch2::Catch2WithMain)
    add_test(NAME storage COMMAND storage)
    if(${SanitizerTests})
        target_compile_options(storage PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(storage PRIVATE -fsanitize=address,undefined)
    endif()
endif()

#
# matrix test
#
if(${CUDA_ENABLED})
    # TODO: adapt
    #cuda_add_executable(matrix matrix.cu ../src/generic/matrix.cu ../src/generic/utility.cu ../src/generic/kernels.cu)
    #cuda_add_cublas_to_target(matrix)
    #cuda_add_cufft_to_target(matrix)
    #target_link_libraries(matrix ${CUDA_cusolver_LIBRARY})
else()
    add_executable(matrix matrix.cpp)
    target_link_libraries(matrix Ensign::Ensign Catch2::Catch2WithMain)
    add_test(NAME matrix COMMAND matrix)
    if(${SanitizerTests})
        target_compile_options(matrix PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(matrix PRIVATE -fsanitize=address,undefined)
    endif()
endif()

#
# coefficient test
#
if(${CUDA_ENABLED})
    # TODO: adapt
    #cuda_add_executable(coefficients coefficients.cu ../src/lr/coefficients.cu ../src/generic/utility.cu ../src/generic/matrix.cu ../src/generic/kernels.cu)
    #cuda_add_cublas_to_target(coefficients)
    #cuda_add_cufft_to_target(coefficients)
    #target_link_libraries(coefficients ${CUDA_cusolver_LIBRARY})
else()
    add_executable(coefficients coefficients.cpp)
    target_link_libraries(coefficients Ensign::Ensign Catch2::Catch2WithMain)
    add_test(NAME coefficients COMMAND coefficients)
    if(${SanitizerTests})
        target_compile_options(coefficients PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(coefficients PRIVATE -fsanitize=address,undefined)
    endif()
endif()

#
# low-rank test
#
if(${CUDA_ENABLED})
    # TODO: adapt
    #cuda_add_executable(lr lr.cu ../src/lr/lr.cu ../src/lr/coefficients.cu ../src/generic/utility.cu ../src/generic/matrix.cu ../src/generic/kernels.cu)
    #cuda_add_cublas_to_target(lr)
    #cuda_add_cufft_to_target(lr)
    #target_link_libraries(lr ${CUDA_curand_LIBRARY})
    #target_link_libraries(lr ${CUDA_cusolver_LIBRARY})
else()
    add_executable(lr lr.cpp)
    target_link_libraries(lr Ensign::Ensign Catch2::Catch2WithMain)
    add_test(NAME lr COMMAND lr)
    if(${SanitizerTests})
        target_compile_options(lr PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(lr PRIVATE -fsanitize=address,undefined)
    endif()
endif()

if(NOT ${CUDA_ENABLED})
#
# Interpolatory LR test
#
add_executable(interpolatory interpolatory.cpp)
target_link_libraries(interpolatory Ensign::Ensign Catch2::Catch2WithMain)
add_test(NAME interpolatory COMMAND interpolatory)
if(${SanitizerTests})
    target_compile_options(interpolatory PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(interpolatory PRIVATE -fsanitize=address,undefined)
endif()

#
# index test
#
add_executable(index index.cpp)
target_link_libraries(index Ensign::Ensign Catch2::Catch2WithMain)
add_test(NAME index COMMAND index)
if(${SanitizerTests})
    target_compile_options(index PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(index PRIVATE -fsanitize=address,undefined)
endif()

#
# tensor test
#
add_executable(tensor tensor.cpp)
target_link_libraries(tensor Ensign::Ensign Catch2::Catch2WithMain)
add_test(NAME tensor COMMAND tensor)
if(${SanitizerTests})
    target_compile_options(tensor PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(tensor PRIVATE -fsanitize=address,undefined)
endif()

#
# Alfven waves test
#
add_executable(alfven_waves_test alfven_waves.cpp)
target_link_libraries(alfven_waves_test Ensign::Ensign Catch2::Catch2WithMain)
add_test(NAME alfven_waves COMMAND alfven_waves_test)
if(${SanitizerTests})
    target_compile_options(alfven_waves_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(alfven_waves_test PRIVATE -fsanitize=address,undefined)
endif()

#
# LHD waves test
#
add_executable(lhd_instability_test lhd_instability.cpp)
target_link_libraries(lhd_instability_test Ensign::Ensign Catch2::Catch2WithMain)
add_test(NAME lhd_instability COMMAND lhd_instability_test)
if(${SanitizerTests})
    target_compile_options(lhd_instability_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(lhd_instability_test PRIVATE -fsanitize=address,undefined)
endif()

#
# Drift-kinetic test
#
add_executable(drift_kinetics_test drift_kinetics.cpp)
target_link_libraries(drift_kinetics_test Ensign::Ensign Catch2::Catch2WithMain)
add_test(NAME drift_kinetics COMMAND drift_kinetics_test)
if(${SanitizerTests})
    target_compile_options(drift_kinetics_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(drift_kinetics_test PRIVATE -fsanitize=address,undefined)
endif()

endif()

# Weighted K-L integrator and rank control on small CPU grids
if(NOT CUDA_ENABLED)
  add_executable(kl_rk_test kl_rk.cpp vp_kl.cpp)
  target_link_libraries(kl_rk_test Ensign::Ensign Catch2::Catch2WithMain)
  add_test(NAME kl_rk COMMAND kl_rk_test)
  if(SanitizerTests)
    target_compile_options(kl_rk_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(kl_rk_test PRIVATE -fsanitize=address,undefined)
  endif()
endif()

# Exercise the built example on the configured backend, including CUDA builds.
add_test(NAME kl_driver COMMAND ${CMAKE_COMMAND}
  "-DEXE=$<TARGET_FILE:vlasov_poisson_adapt>"
  "-DDEVICE=$<IF:$<BOOL:${CUDA_ENABLED}>,gpu,cpu>"
  -P "${CMAKE_CURRENT_SOURCE_DIR}/kl_driver.cmake")
if(CUDA_ENABLED)
  set_tests_properties(kl_driver PROPERTIES LABELS gpu)
endif()
