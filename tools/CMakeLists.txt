# Command-line tools that run the core library over image folders: build the
# object database, evaluate it, calibrate a camera and replay AR. They land in
# build/bin next to the app.

foreach(tool deskscope-db deskscope-eval)
  string(REPLACE "-" "_" source ${tool})
  add_executable(${tool} src/${source}.cpp)
  target_link_libraries(${tool} PRIVATE Deskscope::core opencv_imgcodecs deskscope_warnings)
endforeach()

# Calibration and AR replay (deskscope-calibrate, deskscope-ar)
add_subdirectory(ar)
