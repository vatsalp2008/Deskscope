# What the app draws, as a library: the session (pipeline, recognisers,
# keys), the style effects and the view. The app shows it in a window;
# deskscope-render (tools/) writes the same view to a video file.
add_library(deskscope_view STATIC
  src/display.cpp
  src/effects.cpp
  src/session.cpp
)
target_include_directories(deskscope_view PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(deskscope_view PUBLIC Deskscope::core PRIVATE deskscope_warnings)

add_executable(deskscope
  src/main.cpp
  src/source.cpp
)
target_link_libraries(deskscope PRIVATE
  deskscope_view
  opencv_imgcodecs opencv_videoio opencv_highgui
  deskscope_warnings)
