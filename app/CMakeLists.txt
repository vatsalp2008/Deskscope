add_executable(deskscope
  src/display.cpp
  src/main.cpp
  src/session.cpp
  src/source.cpp
)
target_link_libraries(deskscope PRIVATE
  Deskscope::core
  opencv_imgcodecs opencv_videoio opencv_highgui
  deskscope_warnings)
