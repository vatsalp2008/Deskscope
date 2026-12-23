add_executable(deskscope src/main.cpp)
target_link_libraries(deskscope PRIVATE
  Deskscope::core
  opencv_imgcodecs opencv_videoio opencv_highgui
  deskscope_warnings)
