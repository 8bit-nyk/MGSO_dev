CMAKE_MINIMUM_REQUIRED(VERSION 3.24)

SET(PROJECT_NAME GSO)
PROJECT(${PROJECT_NAME} LANGUAGES CXX CUDA)


# Settings
IF(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE RelWithDebInfo)
ENDIF()
set(BUILD_TYPE RelWithDebInfo)

set(CUDA_ARCHITECTURES native)
set(CUDA_STANDARD 17)
set(CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CXX_STANDARD_REQUIRED ON)

set(CAFFE2_USE_CUDNN on)

set(EXECUTABLE_OUTPUT_PATH bin)
set(LIBRARY_OUTPUT_PATH lib)

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
message ("The CMAKE prefix path is: ${CMAKE_PREFIX_PATH}")


# flags
set(CMAKE_CXX_FLAGS
    "${SSE_FLAGS}"
)
set(CMAKE_CXX_FLAGS_DEBUG
	"-O2 -g -fno-omit-frame-pointer -DEIGEN_INITIALIZE_MATRICES_WITH_NAN -DDEBUG ${STACKTRACE_DEFINES}"
)
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO
	"-O3 -g -fno-omit-frame-pointer ${STACKTRACE_DEFINES}"
)
set(CMAKE_CXX_FLAGS_RELEASE
	"-O3 -DNDEBUG"
)

if (MSVC)
     set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /EHsc")
endif (MSVC)

add_definitions("-DENABLE_SSE")


# Pre-built Libaries
set(Torch_DIR /home/gy/devel/utility/libtorch/share/cmake/Torch)
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS} -pthread")

find_package(OpenCV 4)

# required
find_package(CUDA REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(SuiteParse REQUIRED)

find_package(Boost COMPONENTS system thread filesystem chrono serialization date_time timer)
IF(${Boost_VERSION} GREATER_EQUAL 106500)
    message("Building with stacktrace support.")
	set(STACKTRACE_LIBRARIES dl)
	set(STACKTRACE_DEFINES "-DSTACKTRACE -DBOOST_STACKTRACE_USE_ADDR2LINE")
ENDIF()
# ignore BOOST deprecated headers
add_definitions("-DBOOST_ALLOW_DEPRECATED_HEADERS")
add_definitions("-DBOOST_BIND_GLOBAL_PLACEHOLDERS")

if (${CMAKE_SYSTEM_NAME} MATCHES "Darwin") # OSX
    set(BOOST_THREAD_LIBRARY boost_thread-mt)
else()
    set(BOOST_THREAD_LIBRARY boost_thread)
endif()

find_package(GTSAM REQUIRED)

find_package(yaml-cpp REQUIRED)
find_package(jsoncpp REQUIRED)

find_package(OpenGL REQUIRED)
find_package(glm REQUIRED)
find_package(glfw3 REQUIRED)

find_package(realsense2)

# optional
find_package(LibZip QUIET)
find_package(Pangolin)


# Includes
include_directories(
	${PROJECT_SOURCE_DIR}
	${PROJECT_SOURCE_DIR}/dmvio
	${PROJECT_SOURCE_DIR}/dmvio/dso
	${PROJECT_SOURCE_DIR}/thirdparty/Sophus
	${PROJECT_SOURCE_DIR}/thirdparty/sse2neon
	${EIGEN3_INCLUDE_DIR}
	${GTSAM_INCLUDE_DIR}
	${OPENGL_INCLUDE_DIR}
) 

IF(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    MESSAGE(Mac OS X specific code)
    include_directories(/usr/local/include)
    link_directories(/usr/local/lib)
ENDIF(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")


# Compiled Libaries
# simple_knn
add_library(simple_knn SHARED
	${PROJECT_SOURCE_DIR}/thirdparty/simple-knn/simple_knn.cu
    ${PROJECT_SOURCE_DIR}/thirdparty/simple-knn/simple_knn.h
    ${PROJECT_SOURCE_DIR}/thirdparty/simple-knn/spatial.cu
    ${PROJECT_SOURCE_DIR}/thirdparty/simple-knn/spatial.h)

target_link_libraries(simple_knn "${TORCH_LIBRARIES}")

# 3DGS cuda differentiable rasterizer
add_library(cuda_rasterizer SHARED
	3DGS/include/operate_points.h
	3DGS/src/operate_points.cu
	3DGS/include/rasterize_points.h
	3DGS/src/rasterize_points.cu
    cuda_rasterizer/auxiliary.h
    cuda_rasterizer/backward.cu
    cuda_rasterizer/backward.h
    cuda_rasterizer/config.h
    cuda_rasterizer/forward.cu
    cuda_rasterizer/forward.h
    cuda_rasterizer/operate_points.h
    cuda_rasterizer/rasterizer.h
    cuda_rasterizer/rasterizer_impl.cu
    cuda_rasterizer/rasterizer_impl.h)
set_target_properties(cuda_rasterizer PROPERTIES CUDA_ARCHITECTURES "75;86")
# target_compile_features(cuda_rasterizer PUBLIC cxx_std_17)
target_include_directories(cuda_rasterizer PRIVATE
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(cuda_rasterizer
    glm::glm
    "${TORCH_LIBRARIES}"
	Eigen3::Eigen)

# 3DGS GUI
add_library(imgui SHARED
	3DGSviewer/imgui/imconfig.h
    3DGSviewer/imgui/imgui_demo.cpp
    3DGSviewer/imgui/imgui_draw.cpp
    3DGSviewer/imgui/imgui_impl_glfw.cpp
    3DGSviewer/imgui/imgui_impl_glfw.h
    3DGSviewer/imgui/imgui_impl_opengl3_loader.h
    3DGSviewer/imgui/imgui_impl_opengl3.cpp
    3DGSviewer/imgui/imgui_impl_opengl3.h
    3DGSviewer/imgui/imgui_internal.h
    3DGSviewer/imgui/imgui_tables.cpp
    3DGSviewer/imgui/imgui_widgets.cpp
    3DGSviewer/imgui/imgui.cpp
    3DGSviewer/imgui/imgui.h
    3DGSviewer/imgui/imstb_rectpack.h
    3DGSviewer/imgui/imstb_textedit.h
    3DGSviewer/imgui/imstb_truetype.h)
target_link_libraries(imgui glfw OpenGL::GL)


set(DSO_SOURCE_DIR ${PROJECT_SOURCE_DIR}/dmvio/dso)

# DSO Source files
set(dso_SOURCE_FILES
        ${DSO_SOURCE_DIR}/FullSystem/FullSystem.cpp
        ${DSO_SOURCE_DIR}/FullSystem/FullSystemOptimize.cpp
        ${DSO_SOURCE_DIR}/FullSystem/FullSystemOptPoint.cpp
        ${DSO_SOURCE_DIR}/FullSystem/FullSystemLogs.cpp
        ${DSO_SOURCE_DIR}/FullSystem/FullSystemMarginalize.cpp
        ${DSO_SOURCE_DIR}/FullSystem/Residuals.cpp
        ${DSO_SOURCE_DIR}/FullSystem/CoarseTracker.cpp
        ${DSO_SOURCE_DIR}/FullSystem/CoarseInitializer.cpp
        ${DSO_SOURCE_DIR}/FullSystem/ImmaturePoint.cpp
        ${DSO_SOURCE_DIR}/FullSystem/HessianBlocks.cpp
        ${DSO_SOURCE_DIR}/FullSystem/PixelSelector2.cpp
		${DSO_SOURCE_DIR}/OptimizationBackend/EnergyFunctional.cpp
		${DSO_SOURCE_DIR}/OptimizationBackend/AccumulatedTopHessian.cpp
		${DSO_SOURCE_DIR}/OptimizationBackend/AccumulatedSCHessian.cpp
		${DSO_SOURCE_DIR}/OptimizationBackend/EnergyFunctionalStructs.cpp
		${DSO_SOURCE_DIR}/util/settings.cpp
		${DSO_SOURCE_DIR}/util/Undistort.cpp
		${DSO_SOURCE_DIR}/util/globalCalib.cpp
		)

set(dmvio_SOURCE_FILES_no_GUI
		dmvio/IMU/IMUIntegration.cpp
		dmvio/GTSAMIntegration/Sim3GTSAM.cpp
        dmvio/IMUInitialization/GravityInitializer.cpp
		dmvio/IMU/IMUTypes.cpp
		dmvio/IMU/IMUSettings.cpp
		dmvio/util/TimeMeasurement.cpp
		dmvio/GTSAMIntegration/BAGTSAMIntegration.cpp
		dmvio/IMU/CoarseIMULogic.cpp
		dmvio/IMU/BAIMULogic.cpp
		dmvio/GTSAMIntegration/PoseTransformation.cpp
		dmvio/GTSAMIntegration/Marginalization.cpp
		dmvio/GTSAMIntegration/PoseTransformationIMU.cpp
		dmvio/GTSAMIntegration/PoseTransformationFactor.cpp
        dmvio/IMUInitialization/CoarseIMUInitOptimizer.cpp
        dmvio/IMUInitialization/IMUInitializer.cpp
		dmvio/IMU/IMUUtils.cpp
        dmvio/IMUInitialization/IMUInitSettings.cpp
		dmvio/GTSAMIntegration/GTSAMUtils.cpp
		dmvio/GTSAMIntegration/DelayedMarginalization.cpp
        dmvio/IMUInitialization/PoseGraphBundleAdjustment.cpp
        dmvio/GTSAMIntegration/FEJValues.cpp
        dmvio/IMUInitialization/IMUInitializerStates.cpp
        dmvio/IMUInitialization/IMUInitializerLogic.cpp
        dmvio/IMUInitialization/IMUInitializerTransitions.cpp
		dmvio/GTSAMIntegration/AugmentedScatter.cpp
		dmvio/live/FrameContainer.cpp
		dmvio/live/IMUInterpolator.cpp
        dmvio/util/MainSettings.cpp
        dmvio/live/FrameSkippingStrategy.cpp
		dmvio/live/DatasetSaver.cpp
		)

add_library(gaussian_mapper SHARED
		thirdparty/tinyply/tinyply.h
		thirdparty/tinyply/tinyply.cpp
		3DGS/include/gaussian_keyframe.h
		3DGS/include/gaussian_model.h
		3DGS/include/gaussian_parameters.h
		3DGS/include/gaussian_rasterizer.h
		3DGS/include/gaussian_renderer.h
		3DGS/include/gaussian_scene.h
		3DGS/include/gaussian_trainer.h
		3DGS/include/general_utils.h
		3DGS/include/graphics_utils.h
		3DGS/include/loss_utils.h
		3DGS/include/sh_utils.h
		3DGS/include/tensor_utils.h
		3DGS/include/camera.h
		3DGS/include/point_cloud.h
		3DGS/include/point2d.h
		3DGS/include/point3d.h
		3DGS/include/types.h
		3DGS/src/gaussian_keyframe.cpp
		3DGS/src/gaussian_model.cpp
		3DGS/src/gaussian_parameters.cpp
		3DGS/src/gaussian_rasterizer.cpp
		3DGS/src/gaussian_renderer.cpp
		3DGS/src/gaussian_scene.cpp
		3DGS/src/gaussian_trainer.cpp)
target_link_libraries(gaussian_mapper
		${OpenCV_LIBRARIES}
		jsoncpp_lib
		"${TORCH_LIBRARIES}"
		Eigen3::Eigen
		simple_knn
		cuda_rasterizer)

set(gaussian_viewer_SOURCE_FILES
		3DGSviewer/drawer_utils.h
		3DGSviewer/imgui_viewer.cpp
		3DGSviewer/imgui_viewer.h
		3DGSviewer/map_drawer.h
		3DGSviewer/map_drawer.cpp)

set(3DGS_Integration_SOURCE_FILES
		3DGSIntegration/gaussian_mapper.h
		3DGSIntegration/gaussian_mapper.cpp
		3DGSIntegration/gaussian_mapper_utils.cpp
		3DGSIntegration/gaussian_mapper_IO.cpp)


# decide if we have pangolin
if (Pangolin_FOUND)
	message ("OPENCV Directory: ${OpenCV_DIR}")
	message("OpenCV_LIBS=${OpenCV_LIBS}")
	message("--- found PANGOLIN, compiling with pangolin library.")
	include_directories( ${Pangolin_INCLUDE_DIRS} ) 
	set(dso_pangolin_SOURCE_FILES
			${DSO_SOURCE_DIR}/IOWrapper/Pangolin/KeyFrameDisplay.cpp
			${DSO_SOURCE_DIR}/IOWrapper/Pangolin/PangolinDSOViewer.cpp
			${DSO_SOURCE_DIR}/IOWrapper/Pangolin/FollowCamMode.cpp)
	set(HAS_PANGOLIN 1)
else ()
	message("--- could not find PANGOLIN, not compiling with pangolin library.")
	set(dso_pangolin_SOURCE_FILES )
	set(HAS_PANGOLIN 0)
endif ()

if(HAS_PANGOLIN)
	set(dmvio_SOURCE_FILES
		${dmvio_SOURCE_FILES_no_GUI}
		dmvio/util/SettingsUtil.cpp
	)
else()
	set(dmvio_SOURCE_FILES
		${dmvio_SOURCE_FILES_no_GUI}
		dmvio/util/SettingsUtil_no_pango.cpp
	)
endif()

# decide if we have openCV
if (OpenCV_FOUND)
	message("--- found OpenCV, compiling with opencv library.")
	include_directories( ${OpenCV_INCLUDE_DIRS} )
	set(dso_opencv_SOURCE_FILES
			${DSO_SOURCE_DIR}/IOWrapper/OpenCV/ImageDisplay_OpenCV.cpp
			${DSO_SOURCE_DIR}/IOWrapper/OpenCV/ImageRW_OpenCV.cpp)
	set(HAS_OPENCV 1)
else ()
	message("--- could not find OpenCV, not compiling with opencv library.")
	message("    this means there will be no image display, and image read / load functionality.")
	set(dso_opencv_SOURCE_FILES
			${DSO_SOURCE_DIR}/IOWrapper/ImageDisplay_dummy.cpp
			${DSO_SOURCE_DIR}/IOWrapper/ImageRW_dummy.cpp)
	set(HAS_OPENCV 0)
endif ()

# decide if we have ziplib.
if (LIBZIP_LIBRARY)
	message("--- found ziplib (${LIBZIP_VERSION}), compiling with zip capability.")
	add_definitions(-DHAS_ZIPLIB=1)
	include_directories( ${LIBZIP_INCLUDE_DIR_ZIP} ${LIBZIP_INCLUDE_DIR_ZIPCONF} ) 
else()
	message("--- not found ziplib (${LIBZIP_LIBRARY}), compiling without zip capability.")
	set(LIBZIP_LIBRARY "")
endif()

# compile main library.
if(HAS_PANGOLIN)
	set(DMVIO_LINKED_LIBRARIES boost_system cxsparse ${BOOST_THREAD_LIBRARY} ${LIBZIP_LIBRARY} ${Pangolin_LIBRARIES} ${OpenCV_LIBS} gtsam ${YAML_CPP_LIBRARIES} ${STACKTRACE_LIBRARIES})
else()
	set(DMVIO_LINKED_LIBRARIES boost_system cxsparse ${BOOST_THREAD_LIBRARY} ${LIBZIP_LIBRARY} ${OpenCV_LIBS} gtsam ${YAML_CPP_LIBRARIES} ${STACKTRACE_LIBRARIES})
endif()

include_directories( ${CSPARSE_INCLUDE_DIR} ${CHOLMOD_INCLUDE_DIR} ${YAML_CPP_INCLUDE_DIR})
add_library(dmvio ${dso_SOURCE_FILES} ${dmvio_SOURCE_FILES} ${dso_opencv_SOURCE_FILES} ${dso_pangolin_SOURCE_FILES})
set_property(TARGET dmvio PROPERTY POSITION_INDEPENDENT_CODE ON)
add_library(GSI SHARED ${3DGS_Integration_SOURCE_FILES})

target_link_libraries(GSI dmvio ${DMVIO_LINKED_LIBRARIES} gaussian_mapper)

add_library(gaussian_viewer SHARED ${gaussian_viewer_SOURCE_FILES})
target_link_libraries(gaussian_viewer
		GSI
		imgui
		${OpenCV_LIBRARIES}
		jsoncpp_lib
		"${TORCH_LIBRARIES}"
		glm::glm
		glfw
		OpenGL::GL)

# build main executable (only if we have OpenCV)
if (OpenCV_FOUND)
if (HAS_PANGOLIN)
	message("--- compiling dmvio_dataset.")
	add_executable(dmvio_dataset ${PROJECT_SOURCE_DIR}/example/main_dmvio_dataset.cpp)
	target_link_libraries(dmvio_dataset PRIVATE GSI gaussian_viewer)
else()
	message("--- compiling dmvio_dataset.")
	add_executable(dmvio_dataset ${PROJECT_SOURCE_DIR}/example/main_dmvio_no_pango.cpp)
	target_link_libraries(dmvio_dataset PRIVATE GSI gaussian_viewer)
endif()
else()
	message("--- not building dmvio_dataset, since either don't have openCV or Pangolin.")
endif()
