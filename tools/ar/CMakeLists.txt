# Command-line programs for the geometry stages: calibrating a camera, and
# replaying a recording with augmented reality drawn on it. Self-contained, so
# it is added from the top level on its own.

add_executable(deskscope-calibrate calibrate.cpp)
target_link_libraries(deskscope-calibrate PRIVATE
  Deskscope::core opencv_imgcodecs opencv_videoio deskscope_warnings)

add_executable(deskscope-ar ar.cpp)
target_link_libraries(deskscope-ar PRIVATE
  Deskscope::core opencv_imgcodecs opencv_videoio deskscope_warnings)
