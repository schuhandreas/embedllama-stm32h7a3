cmake_minimum_required(VERSION 3.22)

#
# This file is generated only once,
# and is not re-generated if converter is called multiple times.
#
# User is free to modify the file as much as necessary
#

# Setup compiler settings
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)


# Define the build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug")
endif()

# Set the project name
set(CMAKE_PROJECT_NAME llama2c-stm32h7a3)

# Enable compile command to ease indexing with e.g. clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS TRUE)

# Core project settings
project(${CMAKE_PROJECT_NAME})
message("Build type: " ${CMAKE_BUILD_TYPE})

# Enable CMake support for ASM and C languages
enable_language(C ASM)

# Create an executable object type
add_executable(${CMAKE_PROJECT_NAME})

# Optional performance flags (opt-in; may slightly change floating-point results)
option(LLAMA_FAST_MATH "Enable aggressive float optimizations (-ffast-math)" OFF)
if(LLAMA_FAST_MATH)
    target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE
        -ffast-math
        -ffp-contract=fast
        -fno-math-errno
    )
endif()

# Optional: CMSIS-DSP integration.
# Set CMSIS_DSP_DIR to a folder containing Include/arm_math.h and Source/...
# Example (Windows STM32Cube FW repo):
#   C:/Users/<you>/STM32Cube/Repository/STM32Cube_FW_H7_V*/Drivers/CMSIS/DSP
set(CMSIS_DSP_DIR "" CACHE PATH "Path to CMSIS-DSP (Drivers/CMSIS/DSP) directory")
option(LLAMA_USE_CMSIS_DSP "Use CMSIS-DSP in hot loops" OFF)
option(LLAMA_CMSIS_DSP_FULL "Build and link full CMSIS-DSP sources as a static library" OFF)
option(LLAMA_CMSIS_DSP_PROBE "Enable CMSIS-DSP link probe (arm_dot_prod_f32)" OFF)

# Convenience auto-detect for a typical STM32Cube firmware repository checkout on Windows.
if((LLAMA_USE_CMSIS_DSP OR LLAMA_CMSIS_DSP_PROBE OR LLAMA_CMSIS_DSP_FULL) AND NOT CMSIS_DSP_DIR AND DEFINED ENV{USERPROFILE})
    file(GLOB _cmsis_dsp_candidates LIST_DIRECTORIES true
        "$ENV{USERPROFILE}/STM32Cube/Repository/STM32Cube_FW_H7_*/Drivers/CMSIS/DSP"
    )
    list(LENGTH _cmsis_dsp_candidates _cand_len)
    if(_cand_len GREATER 0)
        list(GET _cmsis_dsp_candidates 0 CMSIS_DSP_DIR)
    endif()
endif()

# Normalize to CMake-style paths (forward slashes) to avoid accidental escape
# sequences like "\U" when CMake writes glob-verification scripts on Windows.
# Important: do this after auto-detection has had a chance to set CMSIS_DSP_DIR.
set(CMSIS_DSP_DIR_CMAKE "${CMSIS_DSP_DIR}")
if(CMSIS_DSP_DIR_CMAKE)
    file(TO_CMAKE_PATH "${CMSIS_DSP_DIR_CMAKE}" CMSIS_DSP_DIR_CMAKE)
endif()

set(_cmsis_have_arm_math_h 0)
if((LLAMA_USE_CMSIS_DSP OR LLAMA_CMSIS_DSP_PROBE OR LLAMA_CMSIS_DSP_FULL) AND CMSIS_DSP_DIR_CMAKE AND EXISTS "${CMSIS_DSP_DIR_CMAKE}/Include/arm_math.h")
    set(_cmsis_have_arm_math_h 1)
    target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE "${CMSIS_DSP_DIR_CMAKE}/Include")

    # CMSIS-DSP headers depend on CMSIS Core (e.g., cmsis_compiler.h).
    # When using an external STM32Cube FW checkout for CMSIS-DSP, include its Core headers too.
    set(_cmsis_core_include_dir "${CMSIS_DSP_DIR_CMAKE}/../Core/Include")
    if(EXISTS "${_cmsis_core_include_dir}/cmsis_compiler.h")
        target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE "${_cmsis_core_include_dir}")
    endif()

    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE ARM_MATH_CM7 ARM_MATH_LOOPUNROLL)

    if(LLAMA_CMSIS_DSP_FULL)
        target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE LLAMA_CMSIS_DSP_FULL=1)
        add_library(cmsis_dsp STATIC)
        target_include_directories(cmsis_dsp PUBLIC "${CMSIS_DSP_DIR_CMAKE}/Include")
        if(EXISTS "${_cmsis_core_include_dir}/cmsis_compiler.h")
            target_include_directories(cmsis_dsp PUBLIC "${_cmsis_core_include_dir}")
        endif()
        target_compile_definitions(cmsis_dsp PUBLIC ARM_MATH_CM7 ARM_MATH_LOOPUNROLL)
        file(GLOB_RECURSE _cmsis_dsp_sources CONFIGURE_DEPENDS
            "${CMSIS_DSP_DIR_CMAKE}/Source/*.c"
        )
        if(NOT _cmsis_dsp_sources)
            message(FATAL_ERROR "LLAMA_CMSIS_DSP_FULL=ON but no CMSIS-DSP sources found under ${CMSIS_DSP_DIR_CMAKE}/Source")
        endif()
        target_sources(cmsis_dsp PRIVATE ${_cmsis_dsp_sources})
        target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE cmsis_dsp)
    else()
        # Minimal build: compile only what we currently use.
        if(EXISTS "${CMSIS_DSP_DIR_CMAKE}/Source/BasicMathFunctions/arm_dot_prod_f32.c")
            target_sources(${CMAKE_PROJECT_NAME} PRIVATE
                "${CMSIS_DSP_DIR_CMAKE}/Source/BasicMathFunctions/arm_dot_prod_f32.c"
            )
        elseif(LLAMA_USE_CMSIS_DSP)
            message(FATAL_ERROR "LLAMA_USE_CMSIS_DSP=ON but arm_dot_prod_f32.c not found under ${CMSIS_DSP_DIR_CMAKE}/Source/BasicMathFunctions")
        endif()
    endif()
endif()

if(LLAMA_USE_CMSIS_DSP)
    if(NOT _cmsis_have_arm_math_h)
        message(FATAL_ERROR "LLAMA_USE_CMSIS_DSP=ON but arm_math.h not found. Set CMSIS_DSP_DIR to .../Drivers/CMSIS/DSP")
    endif()
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE LLAMA_USE_CMSIS_DSP=1)
endif()

if(LLAMA_CMSIS_DSP_PROBE)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE LLAMA_CMSIS_DSP_PROBE=1)

    # Make probe behavior deterministic (don’t rely on __has_include in C code).
    set(_cmsis_dsp_dir_c "${CMSIS_DSP_DIR_CMAKE}")
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
        LLAMA_HAVE_ARM_MATH_H=${_cmsis_have_arm_math_h}
        LLAMA_CMSIS_DSP_DIR_STR="${_cmsis_dsp_dir_c}"
    )

    if(_cmsis_have_arm_math_h)
        message(STATUS "CMSIS-DSP probe: using CMSIS_DSP_DIR='${CMSIS_DSP_DIR_CMAKE}'")
    else()
        message(WARNING "CMSIS-DSP probe enabled but arm_math.h was not found. Set -DCMSIS_DSP_DIR=.../Drivers/CMSIS/DSP")
    endif()
endif()

# Add STM32CubeMX generated sources
add_subdirectory(cmake/stm32cubemx)



# start codex addition

set(MODEL_BIN ${CMAKE_CURRENT_SOURCE_DIR}/weights/stories260K.bin)
set(MODEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/stories260K.o)
set(TOKENIZER_BIN ${CMAKE_CURRENT_SOURCE_DIR}/weights/tok512.bin)
set(TOKENIZER_OBJ ${CMAKE_CURRENT_BINARY_DIR}/tok512.o)

if(EXISTS ${MODEL_BIN})
    if(NOT CMAKE_OBJCOPY)
        find_program(CMAKE_OBJCOPY NAMES ${CMAKE_OBJCOPY} arm-none-eabi-objcopy objcopy)
    endif()
    if(NOT CMAKE_OBJCOPY)
        message(FATAL_ERROR "objcopy tool not available; cannot embed model weights")
    endif()
    add_custom_command(
        OUTPUT ${MODEL_OBJ}
        COMMAND ${CMAKE_OBJCOPY} -I binary -O elf32-littlearm -B arm --rename-section .data=.rodata,alloc,load,readonly,data,contents ${MODEL_BIN} ${MODEL_OBJ}
        DEPENDS ${MODEL_BIN}
        COMMENT "Embedding TinyStories weights"
    )
    add_custom_target(model_weights DEPENDS ${MODEL_OBJ})
    add_dependencies(${CMAKE_PROJECT_NAME} model_weights)
    target_sources(${CMAKE_PROJECT_NAME} PRIVATE ${MODEL_OBJ})

    get_filename_component(MODEL_BIN_ABS ${MODEL_BIN} ABSOLUTE)
    string(REGEX REPLACE "[:/\\\\]" "_" MODEL_BIN_SANITIZED ${MODEL_BIN_ABS})
    string(REPLACE "." "_" MODEL_BIN_SANITIZED ${MODEL_BIN_SANITIZED})
    set(MODEL_START_SYMBOL _binary_${MODEL_BIN_SANITIZED}_start)
    set(MODEL_END_SYMBOL _binary_${MODEL_BIN_SANITIZED}_end)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
        MODEL_WEIGHTS_START_SYMBOL=${MODEL_START_SYMBOL}
        MODEL_WEIGHTS_END_SYMBOL=${MODEL_END_SYMBOL}
    )
else()
    message(WARNING "Model binary stories260K.bin not found; build will exclude weights")
endif()

if(EXISTS ${TOKENIZER_BIN})
    if(NOT CMAKE_OBJCOPY)
        find_program(CMAKE_OBJCOPY NAMES ${CMAKE_OBJCOPY} arm-none-eabi-objcopy objcopy)
    endif()
    if(NOT CMAKE_OBJCOPY)
        message(FATAL_ERROR "objcopy tool not available; cannot embed tokenizer")
    endif()
    add_custom_command(
        OUTPUT ${TOKENIZER_OBJ}
        COMMAND ${CMAKE_OBJCOPY} -I binary -O elf32-littlearm -B arm --rename-section .data=.rodata,alloc,load,readonly,data,contents ${TOKENIZER_BIN} ${TOKENIZER_OBJ}
        DEPENDS ${TOKENIZER_BIN}
        COMMENT "Embedding tokenizer tok512.bin"
    )
    add_custom_target(tokenizer_blob DEPENDS ${TOKENIZER_OBJ})
    add_dependencies(${CMAKE_PROJECT_NAME} tokenizer_blob)
    target_sources(${CMAKE_PROJECT_NAME} PRIVATE ${TOKENIZER_OBJ})

    get_filename_component(TOKENIZER_BIN_ABS ${TOKENIZER_BIN} ABSOLUTE)
    string(REGEX REPLACE "[:/\\\\]" "_" TOKENIZER_BIN_SANITIZED ${TOKENIZER_BIN_ABS})
    string(REPLACE "." "_" TOKENIZER_BIN_SANITIZED ${TOKENIZER_BIN_SANITIZED})
    set(TOKENIZER_START_SYMBOL _binary_${TOKENIZER_BIN_SANITIZED}_start)
    set(TOKENIZER_END_SYMBOL _binary_${TOKENIZER_BIN_SANITIZED}_end)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
        TOKENIZER_START_SYMBOL=${TOKENIZER_START_SYMBOL}
        TOKENIZER_END_SYMBOL=${TOKENIZER_END_SYMBOL}
    )
else()
    message(WARNING "Tokenizer file tok512.bin not found; output will be token ids")
endif()

# end codex addition



# Link directories setup
target_link_directories(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined library search paths
)

# Add sources to executable
target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Core/Src/app.c
    ${CMAKE_CURRENT_SOURCE_DIR}/Core/Src/llama_mcu.c
    ${CMAKE_CURRENT_SOURCE_DIR}/Core/Src/llama_transformer.c
    ${CMAKE_CURRENT_SOURCE_DIR}/Core/Src/tokenizer_mcu.c
    ${CMAKE_CURRENT_SOURCE_DIR}/Core/Src/sampler_mcu.c
)

# Add include paths
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined include paths
)

# Add project symbols (macros)
target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined symbols
)

# Remove wrong libob.a library dependency when using cpp files
list(REMOVE_ITEM CMAKE_C_IMPLICIT_LINK_LIBRARIES ob)

# Add linked libraries
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE
    stm32cubemx

    # Add user defined libraries
)
