# Copy h5 files to binary dir
file(GLOB_RECURSE all_h5_ref_files RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.ref.h5)
foreach(file ${all_h5_ref_files})
  configure_file(${file} ${file} COPYONLY)
endforeach()

# List of all tests
file(GLOB_RECURSE all_tests RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cpp)
if(NOT CudaSupport)
  list(FILTER all_tests EXCLUDE REGEX "nda_cu")
endif()

if(NOT CutensorSupport)
  list(FILTER all_tests EXCLUDE REGEX "cutensor")
endif()

if(NOT MPISupport)
  list(FILTER all_tests EXCLUDE REGEX "mpi")
endif()

if(NOT HDF5Support)
  list(FILTER all_tests EXCLUDE REGEX "h5")
endif()

if(NOT TblisSupport)
  list(FILTER all_tests EXCLUDE REGEX "tblis")
endif()

# Sources in compile_fail/ are expected not to compile, see below
list(FILTER all_tests EXCLUDE REGEX "compile_fail")

macro(SetUpAllTestWithMacroDef extension macrodef)
foreach(test ${all_tests})
  get_filename_component(test_name ${test} NAME_WE)
  string(APPEND test_name "${ARGV0}")
  get_filename_component(test_dir ${test} DIRECTORY)
  add_executable(${test_name} ${test})
  target_link_libraries(${test_name} ${PROJECT_NAME}_c gtest_main ${PROJECT_NAME}_warnings)
  if(HDF5Support)
    target_link_libraries(${test_name} hdf5::hdf5)
  endif()
  target_compile_options(${test_name}  PRIVATE "${ARGV1}")
  set_property(TARGET ${test_name} PROPERTY RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${test_dir})
  add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${test_dir})
  if(MPISupport AND test_name MATCHES "(mpi|nda_sym_grp)" AND NOT MSAN)
    add_test(NAME ${test_name}_np2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} ${CMAKE_CURRENT_BINARY_DIR}/${test_dir}/${test_name} ${MPIEXEC_POSTFLAGS} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${test_dir})
  endif()
  # Make sure that we properly treat NaN even with IntelLLVM's aggressive default optimizations
  if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    target_compile_options(${test_name} PRIVATE -fhonor-nans)
  endif()
  # Run clang-tidy if found
  if(CLANG_TIDY_EXECUTABLE)
    set_target_properties(${test_name} PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXECUTABLE}")
  endif()
  # Run cppcheck if found
  if(CPPCHECK_EXECUTABLE)
    add_custom_command(
      TARGET ${test_name}
      COMMAND ${CPPCHECK_EXECUTABLE}
      --enable=warning,style,performance,portability
      --std=c++20
      --template=gcc
      --verbose
      --force
      --quiet
      ${CMAKE_CURRENT_SOURCE_DIR}/${test}
    )
  endif()
endforeach()
endmacro()

# Regular tests
SetUpAllTestWithMacroDef("" "")

if(Build_SSO_Tests)
  # Rerun all C++ tests with others allocs, using the SS0 with 2 size for handle of the basic_array
  SetUpAllTestWithMacroDef("_SSO_10" "-DNDA_TEST_SSO=10")
  SetUpAllTestWithMacroDef("_SSO_100" "-DNDA_TEST_SSO=100")
  SetUpAllTestWithMacroDef("_MBUCKET_10" "-DNDA_TEST_DEFAULT_ALLOC_MBUCKET=10")
endif()

# Compile-fail tests: build the excluded target and require the expected diagnostic in the output
macro(AddCompileFailTest name regex)
  add_executable(${name} EXCLUDE_FROM_ALL compile_fail/${name}.cpp)
  target_link_libraries(${name} ${PROJECT_NAME}_c ${PROJECT_NAME}_warnings)
  add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${name})
  set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${regex}" RESOURCE_LOCK cmake_build)
endmacro()

AddCompileFailTest(nda_compile_fail_enum_index "Slice arguments must be an nda::IndexType")
