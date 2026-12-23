// Image folders: labels from file names, natural ordering, and listing flat
// and grouped folders. The files are empty; only their names matter here.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "deskscope/dataset.h"

namespace ds = deskscope;
namespace fs = std::filesystem;

namespace {

// A fresh folder under the system temp directory, removed when the test ends.
struct TempFolder {
  fs::path path;
  TempFolder() {
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    path = fs::temp_directory_path() / ("deskscope-dataset-" + std::to_string(ticks));
    fs::create_directories(path);
  }
  ~TempFolder() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  void touch(const std::string& relative) const {
    const fs::path p = path / relative;
    fs::create_directories(p.parent_path());
    std::ofstream(p) << "";
  }
};

std::vector<std::string> fileNames(const std::vector<std::string>& paths) {
  std::vector<std::string> names;
  for (const std::string& p : paths) names.push_back(fs::path(p).filename().string());
  return names;
}

}  // namespace

TEST(LabelFromFilename, RemovesTheExampleIndex) {
  EXPECT_EQ(ds::labelFromFilename("bell_13.png"), "bell");
  EXPECT_EQ(ds::labelFromFilename("game box_20.png"), "game box");
  EXPECT_EQ(ds::labelFromFilename("data/objects/train/knife_00.jpg"), "knife");
  EXPECT_EQ(ds::labelFromFilename("frame_0001.PNG"), "frame");
  EXPECT_EQ(ds::labelFromFilename("pen_7"), "pen");
}

TEST(LabelFromFilename, KeepsEverythingThatIsNotATrailingIndex) {
  EXPECT_EQ(ds::labelFromFilename("my_mug_3.jpg"), "my_mug");  // only the last index goes
  EXPECT_EQ(ds::labelFromFilename("mug.png"), "mug");          // no index
  EXPECT_EQ(ds::labelFromFilename("mug_.png"), "mug_");        // nothing after the underscore
  EXPECT_EQ(ds::labelFromFilename("mug_a1.png"), "mug_a1");    // not all digits
  EXPECT_EQ(ds::labelFromFilename("f1_33.png"), "f1");         // digits inside the label stay
  EXPECT_EQ(ds::labelFromFilename("_07.png"), "");             // nothing left
}

TEST(NaturalLess, ComparesNumbersByValue) {
  EXPECT_TRUE(ds::naturalLess("frame_2.png", "frame_10.png"));
  EXPECT_FALSE(ds::naturalLess("frame_10.png", "frame_2.png"));
  EXPECT_TRUE(ds::naturalLess("frame_0009.png", "frame_0010.png"));
  EXPECT_TRUE(ds::naturalLess("a", "b"));
  EXPECT_TRUE(ds::naturalLess("bell", "bell_1"));
  EXPECT_FALSE(ds::naturalLess("x", "x"));
  // equal values with different padding still have an order, both ways round
  EXPECT_NE(ds::naturalLess("f_7", "f_007"), ds::naturalLess("f_007", "f_7"));

  std::vector<std::string> v = {"f10", "f9", "f100", "f1", "e5"};
  std::sort(v.begin(), v.end(), ds::naturalLess);
  EXPECT_EQ(v, (std::vector<std::string>{"e5", "f1", "f9", "f10", "f100"}));
}

TEST(IsImageFile, GoesByExtensionInAnyCase) {
  EXPECT_TRUE(ds::isImageFile("a.png"));
  EXPECT_TRUE(ds::isImageFile("dir/a.JPG"));
  EXPECT_TRUE(ds::isImageFile("a.jpeg"));
  EXPECT_TRUE(ds::isImageFile("a.tiff"));
  EXPECT_FALSE(ds::isImageFile("a.txt"));
  EXPECT_FALSE(ds::isImageFile("a.csv"));
  EXPECT_FALSE(ds::isImageFile("png"));
}

TEST(ListImages, ListsImagesInNaturalOrderSkippingEverythingElse) {
  TempFolder dir;
  for (const char* name : {"frame_10.png", "frame_2.png", "frame_1.JPG", "notes.txt", ".hidden.png",
                           "sub/frame_0.png"}) {
    dir.touch(name);
  }
  EXPECT_EQ(fileNames(ds::listImages(dir.path.string())),
            (std::vector<std::string>{"frame_1.JPG", "frame_2.png", "frame_10.png"}));
}

TEST(ListLabelledImages, ReadsLabelsFromFileNamesAndSubFolders) {
  TempFolder dir;
  for (const char* name : {"bell_13.png", "bell_2.png", "game box_20.png", "_07.png", "readme.md",
                           "pen/frame_0001.png", "pen/frame_0000.png", "unknown_jar/frame_0000.png",
                           ".cache/x_1.png"}) {
    dir.touch(name);
  }

  const std::vector<ds::LabelledImage> all = ds::listLabelledImages(dir.path.string());
  std::vector<std::string> got;
  for (const ds::LabelledImage& li : all) {
    got.push_back(li.label + ":" + fs::path(li.path).filename().string());
  }
  EXPECT_EQ(got, (std::vector<std::string>{
                     "bell:bell_2.png", "bell:bell_13.png", "game box:game box_20.png",
                     "pen:frame_0000.png", "pen:frame_0001.png", "unknown_jar:frame_0000.png"}));
}

TEST(ListImages, RejectsWhatIsNotAFolder) {
  TempFolder dir;
  dir.touch("a.png");
  EXPECT_THROW(ds::listImages((dir.path / "a.png").string()), std::invalid_argument);
  EXPECT_THROW(ds::listImages((dir.path / "missing").string()), std::invalid_argument);
  EXPECT_THROW(ds::listLabelledImages((dir.path / "missing").string()), std::invalid_argument);
}
