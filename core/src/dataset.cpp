// Image folders and labels from names. The layouts are described in
// dataset.h.

#include "deskscope/dataset.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <system_error>

#include "checks.h"

namespace deskscope {

namespace fs = std::filesystem;

namespace {

bool isDigit(char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }

bool isHidden(const fs::path& p) {
  const std::string name = p.filename().string();
  return !name.empty() && name[0] == '.';
}

fs::path requireFolder(const std::string& folder, const char* where) {
  std::error_code ec;
  const fs::path p(folder);
  detail::require(fs::is_directory(p, ec), where, "'" + folder + "' is not a folder");
  return p;
}

// Image files directly inside dir, unsorted.
std::vector<fs::path> imagesIn(const fs::path& dir) {
  std::vector<fs::path> out;
  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
    if (isHidden(e.path()) || !e.is_regular_file(ec)) continue;
    if (isImageFile(e.path().string())) out.push_back(e.path());
  }
  return out;
}

}  // namespace

bool isImageFile(const std::string& path) {
  std::string ext = fs::path(path).extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  static const char* const known[] = {".png", ".jpg", ".jpeg", ".bmp", ".tif",
                                      ".tiff", ".ppm", ".pgm", ".webp"};
  return std::find(std::begin(known), std::end(known), ext) != std::end(known);
}

bool naturalLess(const std::string& a, const std::string& b) {
  std::size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (isDigit(a[i]) && isDigit(b[j])) {
      // Compare the two numbers by value without converting them, so a run
      // of any length works: skip leading zeros, then the longer run is the
      // larger number, and equal lengths compare digit by digit.
      std::size_t ia = i, jb = j;
      while (ia < a.size() && a[ia] == '0') ia++;
      while (jb < b.size() && b[jb] == '0') jb++;
      std::size_t ea = ia, eb = jb;
      while (ea < a.size() && isDigit(a[ea])) ea++;
      while (eb < b.size() && isDigit(b[eb])) eb++;
      if (ea - ia != eb - jb) return ea - ia < eb - jb;
      const int c = a.compare(ia, ea - ia, b, jb, eb - jb);
      if (c != 0) return c < 0;
      // same value: fewer leading zeros first, so the order is still total
      if (ea - i != eb - j) return ea - i < eb - j;
      i = ea;
      j = eb;
      continue;
    }
    if (a[i] != b[j]) return a[i] < b[j];
    i++;
    j++;
  }
  return a.size() - i < b.size() - j;
}

std::vector<std::string> listImages(const std::string& folder) {
  const fs::path dir = requireFolder(folder, "listImages");
  std::vector<std::string> out;
  for (const fs::path& p : imagesIn(dir)) out.push_back(p.string());
  std::sort(out.begin(), out.end(), [](const std::string& a, const std::string& b) {
    return naturalLess(fs::path(a).filename().string(), fs::path(b).filename().string());
  });
  return out;
}

std::string labelFromFilename(const std::string& filename) {
  std::string stem = fs::path(filename).stem().string();

  // drop a trailing _<digits>, the example index
  const std::size_t us = stem.find_last_of('_');
  if (us != std::string::npos && us + 1 < stem.size() &&
      std::all_of(stem.begin() + static_cast<std::ptrdiff_t>(us) + 1, stem.end(), isDigit)) {
    stem.erase(us);
  }
  return stem;
}

std::vector<LabelledImage> listLabelledImages(const std::string& folder) {
  const fs::path dir = requireFolder(folder, "listLabelledImages");

  std::vector<LabelledImage> out;
  for (const fs::path& p : imagesIn(dir)) {
    std::string label = labelFromFilename(p.string());
    if (!label.empty()) out.push_back({p.string(), std::move(label)});
  }

  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
    if (isHidden(e.path()) || !e.is_directory(ec)) continue;
    const std::string label = e.path().filename().string();
    for (const fs::path& p : imagesIn(e.path())) out.push_back({p.string(), label});
  }

  std::sort(out.begin(), out.end(), [](const LabelledImage& a, const LabelledImage& b) {
    if (a.label != b.label) return a.label < b.label;
    return naturalLess(a.path, b.path);
  });
  return out;
}

}  // namespace deskscope
