cmake_minimum_required(VERSION 3.20)

project(simllm_rnic LANGUAGES C CXX)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(SIMLLM_RNIC_DEV_DEFAULT ON)
else()
    set(SIMLLM_RNIC_DEV_DEFAULT OFF)
endif()

option(SIMLLM_RNIC_BUILD_TESTS
       "Build dependency-free RNIC native tests"
       ${SIMLLM_RNIC_DEV_DEFAULT})
option(SIMLLM_RNIC_BUILD_TOOLS
       "Build RNIC validation tools"
       ${SIMLLM_RNIC_DEV_DEFAULT})
option(SIMLLM_RNIC_WARNINGS_AS_ERRORS
       "Treat RNIC compiler warnings as errors"
       OFF)

add_library(simllm_rnic STATIC
    src/gpu_device.cpp
    src/host_memory.cpp
    src/pcie_fabric.cpp
    src/qp_lifecycle.cpp
    src/rdma_work_queue.cpp
    src/rnic_anomaly_table.cpp
    src/rnic_cc.cpp
    src/rnic_cmodel_c.cpp
    src/rnic_cmodel_dpi.cpp
    src/rnic_device.cpp
    src/rnic_hw_pipeline.cpp
    src/rnic_hw_profile.cpp
    src/rnic_rx_pipeline.cpp
    src/rnic_subsystem_bus.cpp
    src/rnic_tx_pipeline.cpp
    src/scheduled_collective_cmodel.cpp
    src/session_record.cpp
    src/submission.cpp
    src/work_queue.cpp
)
add_library(simllm::rnic ALIAS simllm_rnic)

target_include_directories(simllm_rnic
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_features(simllm_rnic PUBLIC cxx_std_17)
set_target_properties(simllm_rnic PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(simllm_rnic PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
    if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
        target_compile_options(simllm_rnic PRIVATE -Werror)
    endif()
endif()

if(SIMLLM_RNIC_BUILD_TESTS)
    enable_testing()
    add_executable(simllm_rnic_pcie_fabric_test
        tests/pcie_fabric_test.cpp
    )
    target_link_libraries(simllm_rnic_pcie_fabric_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_pcie_fabric_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_pcie_fabric_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_pcie_fabric_test
             COMMAND simllm_rnic_pcie_fabric_test)

    add_executable(simllm_rnic_work_queue_test
        tests/work_queue_test.cpp
    )
    target_link_libraries(simllm_rnic_work_queue_test PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_work_queue_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_work_queue_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_work_queue_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_work_queue_test
             COMMAND simllm_rnic_work_queue_test)

    add_executable(simllm_rnic_host_memory_test
        tests/host_memory_test.cpp
    )
    target_link_libraries(simllm_rnic_host_memory_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_host_memory_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_host_memory_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_host_memory_test
             COMMAND simllm_rnic_host_memory_test)

    add_executable(simllm_rnic_submission_test
        tests/submission_test.cpp
    )
    target_link_libraries(simllm_rnic_submission_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_submission_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_submission_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_submission_test
             COMMAND simllm_rnic_submission_test)

    add_executable(simllm_rnic_gpu_device_test
        tests/gpu_device_test.cpp
    )
    target_link_libraries(simllm_rnic_gpu_device_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_gpu_device_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_gpu_device_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_gpu_device_test
             COMMAND simllm_rnic_gpu_device_test)

    add_executable(simllm_rnic_device_test
        tests/rnic_device_test.cpp
        tests/session_record_test.cpp
    )
    target_link_libraries(simllm_rnic_device_test PRIVATE simllm::rnic)
    target_compile_definitions(simllm_rnic_device_test PRIVATE
        SIMLLM_RNIC_SESSION_RECORD_EMBEDDED=1
    )
    target_include_directories(simllm_rnic_device_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_device_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_device_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_device_test
             COMMAND simllm_rnic_device_test)

    add_executable(simllm_rnic_cc_test
        tests/rnic_cc_test.cpp
    )
    target_link_libraries(simllm_rnic_cc_test PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_cc_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_cc_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_cc_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_cc_test
             COMMAND simllm_rnic_cc_test)

    add_executable(simllm_rnic_rx_serialized_test tests/rnic_rx_serialized_test.cpp)
    target_link_libraries(simllm_rnic_rx_serialized_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_rx_serialized_test PRIVATE -Wall -Wextra -Wpedantic)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_rx_serialized_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_rx_serialized_test
             COMMAND simllm_rnic_rx_serialized_test "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(simllm_rnic_rx_serialized_test PROPERTIES TIMEOUT 30)

    add_executable(simllm_rnic_cmodel_test
        tests/rnic_cmodel_test.cpp
    )
    target_link_libraries(simllm_rnic_cmodel_test PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_cmodel_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_cmodel_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_cmodel_test PRIVATE -Werror)
        endif()
    endif()
    # The generated anomaly-table projection and the design document it
    # projects both live in the repository docs tree, so the byte comparison
    # runs against the sources rather than a copy.
    set(SIMLLM_RNIC_DOC_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../docs/design")
    add_test(NAME simllm_rnic_cmodel_test
             COMMAND simllm_rnic_cmodel_test
                     "${SIMLLM_RNIC_DOC_DIR}/rnic-anomaly-table.md"
                     "${SIMLLM_RNIC_DOC_DIR}/rnic-cmodel.md"
                     "${CMAKE_CURRENT_BINARY_DIR}")

    add_executable(simllm_rnic_scheduled_collective_cmodel_test
        tests/scheduled_collective_cmodel_test.cpp
    )
    target_link_libraries(simllm_rnic_scheduled_collective_cmodel_test
                          PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_scheduled_collective_cmodel_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_scheduled_collective_cmodel_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_scheduled_collective_cmodel_test
             COMMAND simllm_rnic_scheduled_collective_cmodel_test)

    add_executable(simllm_rnic_subsystem_bus_test
        tests/rnic_subsystem_bus_test.cpp
    )
    target_link_libraries(simllm_rnic_subsystem_bus_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_subsystem_bus_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_subsystem_bus_test PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME simllm_rnic_subsystem_bus_test
             COMMAND simllm_rnic_subsystem_bus_test)

    add_executable(simllm_rnic_dpi_c_test
        tests/rnic_cmodel_dpi_c_test.c
    )
    target_link_libraries(simllm_rnic_dpi_c_test PRIVATE simllm::rnic)
    set_target_properties(simllm_rnic_dpi_c_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        LINKER_LANGUAGE CXX
    )
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_dpi_c_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_dpi_c_test PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_dpi_c_test PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_dpi_c_test PRIVATE /WX)
        endif()
    endif()
    add_test(NAME simllm_rnic_dpi_c_test
             COMMAND simllm_rnic_dpi_c_test "${CMAKE_CURRENT_BINARY_DIR}")

    add_executable(simllm_rnic_rdma_work_queue_test
        tests/rdma_work_queue_test.cpp
    )
    target_link_libraries(simllm_rnic_rdma_work_queue_test PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_rdma_work_queue_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_rdma_work_queue_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_rdma_work_queue_test PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_rdma_work_queue_test PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_rdma_work_queue_test PRIVATE /WX)
        endif()
    endif()
    add_test(NAME simllm_rnic_rdma_work_queue_test
             COMMAND simllm_rnic_rdma_work_queue_test)

    add_executable(simllm_rnic_qp_lifecycle_test
        tests/qp_lifecycle_test.cpp
    )
    target_link_libraries(simllm_rnic_qp_lifecycle_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_qp_lifecycle_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_qp_lifecycle_test PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_qp_lifecycle_test PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_qp_lifecycle_test PRIVATE /WX)
        endif()
    endif()
    add_test(NAME simllm_rnic_qp_lifecycle_test
             COMMAND simllm_rnic_qp_lifecycle_test)

    add_executable(simllm_rnic_hw_pipeline_test
        tests/rnic_hw_pipeline_test.cpp
    )
    target_link_libraries(simllm_rnic_hw_pipeline_test PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_hw_pipeline_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_hw_pipeline_test PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_hw_pipeline_test PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_hw_pipeline_test PRIVATE /WX)
        endif()
    endif()
    add_test(NAME simllm_rnic_hw_pipeline_test
             COMMAND simllm_rnic_hw_pipeline_test)
endif()

if(SIMLLM_RNIC_BUILD_TOOLS)
    add_executable(simllm_rnic_pcie_probe
        tools/pcie_probe.cpp
    )
    target_link_libraries(simllm_rnic_pcie_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_pcie_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_pcie_probe PRIVATE -Werror)
        endif()
    endif()

    add_executable(simllm_rnic_cmodel_probe
        tools/cmodel_probe.cpp
    )
    target_link_libraries(simllm_rnic_cmodel_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_cmodel_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_cmodel_probe PRIVATE -Werror)
        endif()
    endif()

    add_executable(simllm_rnic_wq_probe
        tools/wq_probe.cpp
    )
    target_link_libraries(simllm_rnic_wq_probe PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_wq_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_wq_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_wq_probe PRIVATE -Werror)
        endif()
    endif()

    add_executable(simllm_rnic_session_record_test
        tests/session_record_test.cpp
    )
    target_link_libraries(simllm_rnic_session_record_test PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_session_record_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_session_record_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_session_record_test PRIVATE -Werror)
        endif()
    endif()
endif()

if(SIMLLM_RNIC_BUILD_TESTS AND SIMLLM_RNIC_BUILD_TOOLS)
    set(SIMLLM_RNIC_NEGATIVE_PROBE_CHECK
        "${CMAKE_CURRENT_BINARY_DIR}/check_negative_probe_$<CONFIG>.cmake")
    file(GENERATE
        OUTPUT "${SIMLLM_RNIC_NEGATIVE_PROBE_CHECK}"
        CONTENT [=[
execute_process(
    COMMAND "$<TARGET_FILE:simllm_rnic_wq_probe>"
            "--doorbell-service-ps" "-1"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)
if(NOT result STREQUAL "2")
    message(FATAL_ERROR
        "negative probe returned ${result}, expected 2\n${output}\n${error}")
endif()
set(expected "--doorbell-service-ps must be an unsigned integer")
string(FIND "${error}" "${expected}" match)
if(match EQUAL -1)
    message(FATAL_ERROR
        "negative probe missed parser diagnostic\n${output}\n${error}")
endif()
]=]
    )
    add_test(NAME simllm_rnic_wq_probe_rejects_negative_service
             COMMAND ${CMAKE_COMMAND}
                     -P "${SIMLLM_RNIC_NEGATIVE_PROBE_CHECK}")
endif()

if(SIMLLM_RNIC_BUILD_TOOLS)
    add_executable(simllm_rnic_rx_serialized_probe tools/rx_serialized_probe.cpp)
    target_link_libraries(simllm_rnic_rx_serialized_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_rx_serialized_probe PRIVATE -Wall -Wextra -Wpedantic)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_rx_serialized_probe PRIVATE -Werror)
        endif()
    endif()
endif()

if(SIMLLM_RNIC_BUILD_TOOLS)
    add_executable(simllm_rnic_rx_atomic_successor_probe tools/rx_atomic_successor_probe.cpp)
    target_link_libraries(simllm_rnic_rx_atomic_successor_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_rx_atomic_successor_probe PRIVATE -Wall -Wextra -Wpedantic)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_rx_atomic_successor_probe PRIVATE -Werror)
        endif()
    endif()
endif()

if(SIMLLM_RNIC_BUILD_TOOLS)
    add_executable(simllm_rnic_nic_pacer_control_probe tools/nic_pacer_control_probe.cpp)
    target_link_libraries(simllm_rnic_nic_pacer_control_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_nic_pacer_control_probe PRIVATE -Wall -Wextra -Wpedantic)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_nic_pacer_control_probe PRIVATE -Werror)
        endif()
    endif()

    add_executable(simllm_rnic_subsystem_bus_probe tools/subsystem_bus_probe.cpp)
    target_link_libraries(simllm_rnic_subsystem_bus_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_subsystem_bus_probe PRIVATE -Wall -Wextra -Wpedantic)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_subsystem_bus_probe PRIVATE -Werror)
        endif()
    endif()

    add_executable(simllm_rnic_ci_integrity_probe tools/ci_integrity_probe.cpp)
    target_link_libraries(simllm_rnic_ci_integrity_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_ci_integrity_probe PRIVATE -Wall -Wextra -Wpedantic)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(simllm_rnic_ci_integrity_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_ci_integrity_probe PRIVATE /W4)
    endif()
    if(SIMLLM_RNIC_BUILD_TESTS)
        add_test(NAME simllm_rnic_ci_integrity_test
                 COMMAND simllm_rnic_ci_integrity_probe --mode integrity)
    endif()

    add_executable(simllm_rnic_cmodel_dpi_replay_probe
        tools/cmodel_dpi_replay_probe.cpp
    )
    target_link_libraries(simllm_rnic_cmodel_dpi_replay_probe
                          PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_cmodel_dpi_replay_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_cmodel_dpi_replay_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_cmodel_dpi_replay_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_cmodel_dpi_replay_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_dma_gpu_projection_probe
        tools/dma_gpu_projection_probe.cpp
    )
    target_link_libraries(simllm_rnic_dma_gpu_projection_probe PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_dma_gpu_projection_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_dma_gpu_projection_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_dma_gpu_projection_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_dma_gpu_projection_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_dma_gpu_projection_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_gpu_peer_fabric_probe
        tools/gpu_peer_fabric_probe.cpp
    )
    target_link_libraries(simllm_rnic_gpu_peer_fabric_probe PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_gpu_peer_fabric_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_gpu_peer_fabric_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_gpu_peer_fabric_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_gpu_peer_fabric_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_gpu_peer_fabric_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_rdma_wq_registry_probe
        tools/rdma_wq_registry_probe.cpp
    )
    target_link_libraries(simllm_rnic_rdma_wq_registry_probe PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_rdma_wq_registry_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_rdma_wq_registry_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_rdma_wq_registry_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_rdma_wq_registry_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_rdma_wq_registry_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_qp_lifecycle_probe
        tools/qp_lifecycle_probe.cpp
    )
    target_link_libraries(simllm_rnic_qp_lifecycle_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_qp_lifecycle_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_qp_lifecycle_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_qp_lifecycle_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_qp_lifecycle_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_hw_pipeline_probe
        tools/rnic_hw_pipeline_probe.cpp
    )
    target_link_libraries(simllm_rnic_hw_pipeline_probe PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_hw_pipeline_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_hw_pipeline_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_hw_pipeline_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_hw_pipeline_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_cmodel_facade_extensions_probe
        tools/cmodel_facade_extensions_probe.cpp
    )
    target_link_libraries(simllm_rnic_cmodel_facade_extensions_probe
                          PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_cmodel_facade_extensions_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_cmodel_facade_extensions_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_cmodel_facade_extensions_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_cmodel_facade_extensions_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_cmodel_loss_rx_dcqcn_probe
        tools/cmodel_loss_rx_dcqcn_probe.cpp
    )
    target_link_libraries(simllm_rnic_cmodel_loss_rx_dcqcn_probe
                          PRIVATE simllm::rnic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_cmodel_loss_rx_dcqcn_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_cmodel_loss_rx_dcqcn_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_cmodel_loss_rx_dcqcn_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_cmodel_loss_rx_dcqcn_probe PRIVATE /WX)
        endif()
    endif()

    add_executable(simllm_rnic_rx_service_projection_probe
        tools/rx_service_projection_probe.cpp
    )
    target_link_libraries(simllm_rnic_rx_service_projection_probe
                          PRIVATE simllm::rnic)
    target_include_directories(simllm_rnic_rx_service_projection_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simllm_rnic_rx_service_projection_probe PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_rx_service_projection_probe PRIVATE -Werror)
        endif()
    elseif(MSVC)
        target_compile_options(simllm_rnic_rx_service_projection_probe PRIVATE /W4)
        if(SIMLLM_RNIC_WARNINGS_AS_ERRORS)
            target_compile_options(
                simllm_rnic_rx_service_projection_probe PRIVATE /WX)
        endif()
    endif()
endif()
