build_loadable_extension(splicade "" src/extension.cpp src/plan.cpp)
target_compile_features(splicade_loadable_extension PRIVATE cxx_std_17)
target_include_directories(splicade_loadable_extension PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../splicade-ffi/include")
target_link_libraries(splicade_loadable_extension "${SPLICADE_RUST_LIBRARY}")
if(MSVC)
    target_link_libraries(splicade_loadable_extension
        dbghelp kernel32 ntdll userenv ws2_32)
else()
    target_link_libraries(splicade_loadable_extension dl m pthread rt util)
endif()
