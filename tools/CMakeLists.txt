# Command-line tools that run the core library over image folders and
# recordings: crop objects for the networks, build the object databases,
# evaluate and compare the recognisers, search a gallery, time every stage,
# render the app's view to video, calibrate a camera and replay AR. They land
# in build/bin next to the app.

# Image folders only: no video I/O, so they start on every CI runner.
foreach(tool deskscope-crops deskscope-db deskscope-eval deskscope-search)
  string(REPLACE "-" "_" source ${tool})
  add_executable(${tool} src/${source}.cpp)
  target_link_libraries(${tool} PRIVATE Deskscope::core opencv_imgcodecs deskscope_warnings)
endforeach()

# Recordings as well as folders, through ar/frame_source.h.
add_executable(deskscope-bench src/deskscope_bench.cpp)
target_include_directories(deskscope-bench PRIVATE ar)
target_link_libraries(deskscope-bench PRIVATE
  Deskscope::core opencv_imgcodecs opencv_videoio deskscope_warnings)

# The app's own view, drawn to a video file instead of a window.
add_executable(deskscope-render src/deskscope_render.cpp)
target_include_directories(deskscope-render PRIVATE ar)
target_link_libraries(deskscope-render PRIVATE
  deskscope_view opencv_imgcodecs opencv_videoio deskscope_warnings)

# Calibration and AR replay (deskscope-calibrate, deskscope-ar)
add_subdirectory(ar)
