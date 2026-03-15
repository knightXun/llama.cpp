set(TARGET rkmd-cli)

find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENCV REQUIRED opencv4)
include_directories(${OPENCV_INCLUDE_DIRS})
link_directories(${OPENCV_LIBRARY_DIRS})
# target_link_libraries     (${TARGET} PUBLIC ggml llama)
# target_link_libraries     (${TARGET} PRIVATE Threads::Threads)

set(RK_LIB_PATH "/usr/local/lib" CACHE PATH "Path to Rockchip libraries")
link_directories(${RK_LIB_PATH})


add_executable(${TARGET} rkmd-cli.cpp rk-vlm.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_include_directories(${TARGET} PUBLIC  .)
target_include_directories(${TARGET} PRIVATE ../..)
target_include_directories(${TARGET} PRIVATE ../../vendor)

target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT} Threads::Threads ${OPENCV_LIBRARIES} ${RK_LIB_PATH}/librknnrt.so -fopenmp -ldl -lpthread -lgomp PUBLIC common) 
target_compile_features(${TARGET} PRIVATE cxx_std_17)
