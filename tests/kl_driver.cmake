# The initial rank-one trial forces a retry. Binary fractions let us check the
# final half step exactly, independently of the QR completion on each backend.
set(dir "${CMAKE_CURRENT_BINARY_DIR}/kl-driver-${DEVICE}")
set(stem "kl3_ef_${DEVICE}")
set(samples "${dir}/samples_${stem}.data")
set(fields "${dir}/fields_${stem}.bin")
file(MAKE_DIRECTORY "${dir}")
file(REMOVE "${samples}" "${fields}")
execute_process(
  COMMAND "${EXE}" --device "${DEVICE}" --problem ll --omp_threads 2
    --nx "6 4 4" --nv "8 6 6" --integrator kl --order 3 --ls
    --err ef --r_init 1 --r_min 1 --r_max 2 --tol_inc 1e-12 --tol_dec 0
    --deltat 0.015625 --final_time 0.0546875 --sample_every 3
  WORKING_DIRECTORY "${dir}"
  RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE errors)
if(NOT status STREQUAL "0" OR NOT log MATCHES "accepted=4 retries=1 ")
  message(FATAL_ERROR "Unexpected K-L run (exit ${status})\n${log}\n${errors}")
endif()

file(STRINGS "${samples}" rows REGEX "^[0-9]")
list(LENGTH rows count)
file(SIZE "${fields}" bytes)
math(EXPR expected "3 * 3 * 6 * 4 * 4 * 8")
if(NOT count EQUAL 3 OR NOT bytes EQUAL expected)
  message(FATAL_ERROR "Expected three complete samples, got ${count} rows and ${bytes} bytes")
endif()
list(GET rows 0 initial)
list(GET rows 1 middle)
list(GET rows 2 final)
if(NOT initial MATCHES "^0 0 1 " OR NOT middle MATCHES "^3 0[.]046875 2 "
    OR NOT final MATCHES "^4 0[.]0546875 2 ")
  message(FATAL_ERROR "Unexpected accepted times or ranks\n${rows}")
endif()
