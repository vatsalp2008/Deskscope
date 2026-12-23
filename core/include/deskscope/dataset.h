// Folders of images: frames in order for replay, and labels read from file
// and folder names for building and testing the object database.
//
// Two layouts are understood, and a folder may mix them:
//
//     flat:     train/bell_13.png, train/game box_20.png    label from the file name
//     grouped:  test/bell/frame_0000.png                     label from the sub-folder
//
// The flat layout is how single training stills are kept, one file per
// example; the grouped one is how a recording is kept, many frames of one
// object. Neither needs a separate list of labels that could fall out of step
// with the files.
//
// Only names are read here, never pixels, so this needs no image codecs.
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <string>
#include <vector>

namespace deskscope {

// True if the extension is one OpenCV reads (png, jpg, jpeg, bmp, tif, tiff,
// ppm, pgm, webp), in any case.
bool isImageFile(const std::string& path);

// Orders names as a person would: runs of digits compare by value, so
// frame_2 comes before frame_10. Everything else compares character by
// character. Recordings are usually zero-padded, where this agrees with
// plain sorting, but a folder numbered without padding would otherwise
// replay out of order.
bool naturalLess(const std::string& a, const std::string& b);

// The image files directly inside a folder, as paths, in natural order of
// their names. Hidden files (a leading dot, as macOS leaves on other file
// systems) are skipped. Throws std::invalid_argument if folder is not a
// directory.
std::vector<std::string> listImages(const std::string& folder);

// The label in a training image's name: the file name without its directory
// and extension, and without a trailing "_<digits>" example index.
//
//     bell_13.png       -> bell
//     game box_20.png   -> game box
//     my_mug_3.jpg      -> my_mug    (only the last index is removed)
//     mug.png           -> mug       (no index to remove)
//
// Returns an empty string when nothing is left, as for "_07.png".
std::string labelFromFilename(const std::string& filename);

// One image and what it shows.
struct LabelledImage {
  std::string path;
  std::string label;
};

// Every image in a folder with its label: images directly inside take the
// label in their file name (labelFromFilename), images in a sub-folder take
// the sub-folder's name. Only one level of sub-folders is read. Images whose
// name yields no label are left out. Sorted by label, then in natural order
// of the paths. Throws std::invalid_argument if folder is not a directory.
std::vector<LabelledImage> listLabelledImages(const std::string& folder);

}  // namespace deskscope
