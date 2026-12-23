# Command-line tools that run the core library over image folders: crop
# objects for the networks, build the object databases, evaluate and compare
# the recognisers, calibrate a camera and replay AR. They land in
# build/bin next to the app.

foreach(tool deskscope-crops deskscope-db deskscope-eval)
  string(REPLACE "-" "_" source ${tool})
  add_executable(${tool} src/${source}.cpp)
  target_link_libraries(${tool} PRIVATE Deskscope::core opencv_imgcodecs deskscope_warnings)
endforeach()

# Calibration and AR replay (deskscope-calibrate, deskscope-ar)
add_subdirectory(ar)
