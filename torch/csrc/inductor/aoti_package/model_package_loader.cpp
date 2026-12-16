#if !defined(C10_MOBILE) && !defined(ANDROID)

#include <ATen/Context.h>
#include <ATen/DeviceAccelerator.h>
#include <c10/core/Device.h>
#include <c10/util/FileSystem.h>
#include <c10/util/string_view.h>
#include <c10/util/tempfile.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner.h>

#include <c10/util/irange.h>
#include <fmt/format.h>
#include <miniz.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <regex>
#include <string>
#include <utility>

#ifdef _WIN32
#include <torch/headeronly/util/win32-headers.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace fs = c10::filesystem;

namespace {

const std::string k_separator = "/";

void validate_stream_affinity_configuration(
    bool run_single_threaded,
    bool use_stream_affinity) {
  TORCH_CHECK(
      !use_stream_affinity || !run_single_threaded,
      "use_stream_affinity cannot be enabled when run_single_threaded is true");
}

bool is_windows_drive_root(const std::string& path) {
  return path.size() == 3 &&
      std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':' &&
      path[2] == '/';
}

std::string strip_trailing_separator(const std::string& path) {
  std::string stripped_path = path;
  while (stripped_path.size() > 1 && stripped_path.ends_with(k_separator) &&
         !is_windows_drive_root(stripped_path)) {
    stripped_path.pop_back();
  }
  return stripped_path;
}

std::string append_separator_if_needed(const std::string& path) {
  if (path.empty() || path.ends_with(k_separator)) {
    return path;
  }
  return path + k_separator;
}

std::string remove_duplicate_separator_of_path(const std::string& path) {
  /*
  On Windows, temp file path maybe has duplicate separator.
  Need to remove the duplication:
  Origin: C:/Users/Xuhan/AppData/Local/Temp//tmpl10jfwef/filename
  Processed: C:/Users/Xuhan/AppData/Local/Temp/tmpl10jfwef/filename
  */
  std::string result = path;
  size_t pos = 0;

  while ((pos = result.find("//", pos)) != std::string::npos) {
    result.replace(pos, 2, "/");
  }

  return result;
}

std::string normalize_path_separator(const std::string& orig_path) {
  /*
  On Windows and Linux have different separator:
  On Windows use "\", and the path like: C:\Users\Test\file.txt
  On Linux use "/", and the path like: /home/user/file.txt

  In order to simplify the path operation, we can use this function to
  normalize path separator. It will convert Windows separator to Linux
  separator, and reuse the common code to handle both Windows and Linux
  path.
  On Windows, when we input: "C:\Users\Test\file.txt", the output should be:
  "C:/Users/Test/file.txt". And then, we can process the output like on Linux.
  */
  std::string normalized_path = orig_path;
#ifdef _WIN32
  std::replace(normalized_path.begin(), normalized_path.end(), '\\', '/');
#endif
  normalized_path = remove_duplicate_separator_of_path(normalized_path);
  return normalized_path;
}

bool path_starts_with_directory(
    const std::string& path,
    const std::string& directory) {
  const std::string normalized_path = normalize_path_separator(path);
  const std::string normalized_directory =
      strip_trailing_separator(normalize_path_separator(directory));
  if (normalized_directory.empty()) {
    return false;
  }
  const std::string normalized_directory_with_sep =
      append_separator_if_needed(normalized_directory);
  return normalized_path == normalized_directory ||
      normalized_path.starts_with(normalized_directory_with_sep);
}

void list_files_recursive(
    const std::string& root,
    std::vector<std::string>& out) {
  for (auto const& e : fs::recursive_directory_iterator(root)) {
    if (!fs::is_directory(e)) {
      out.push_back(normalize_path_separator(e.path().string()));
    }
  }
}

std::string create_temp_dir() {
  c10::TempDir temp_dir = c10::make_tempdir("aotinductor_");
  // Transfer ownership of the temp directory path to the caller explicitly.
  // TempDir's destructor calls rmdir()/RemoveDirectory(); clearing the name
  // disables that RAII cleanup and lets callers manage lifecycle via
  // fs::remove_all().
  std::string path = temp_dir.name;
  temp_dir.name.clear();
  return path;
}

std::string detect_file_prefix(
    const std::vector<std::string>& found_filenames) {
  if (found_filenames.size() < 2) {
    return "";
  }

  size_t pos = found_filenames[0].find('/');
  std::string prefix0 = found_filenames[0].substr(0, pos);
  pos = found_filenames[1].find('/');
  std::string prefix1 = found_filenames[1].substr(0, pos);

  if (!prefix0.empty() && !prefix1.empty() && prefix0 == prefix1) {
    return prefix0 + "/";
  }

  return "";
}

const char* object_file_ext() {
#ifdef _WIN32
  return ".obj";
#else
  return ".o";
#endif
}

const char* extension_file_ext() {
#ifdef _WIN32
  return ".pyd";
#else
  return ".so";
#endif
}

bool is_wrapper_library(const std::string& path) {
  return path.ends_with(std::string(".wrapper") + extension_file_ext());
}

void categorize_model_file(
    const std::string& filename,
    const std::string& model_name,
    std::string& cpp_filename,
    std::vector<std::string>& obj_filenames,
    std::string& so_filename,
    std::string& weight_blob_filename) {
  size_t extension_idx = filename.find_last_of('.');
  if (extension_idx == std::string::npos) {
    return;
  }

  std::string extension = filename.substr(extension_idx);
  if (extension == ".cpp") {
    cpp_filename = filename;
  } else if (extension == object_file_ext()) {
    obj_filenames.push_back(filename);
  } else if (extension == extension_file_ext()) {
    // Triton CPU AOTI has multiple .so files: kernel.so + launcher.so
    // alongside wrapper.so. So, prefer *.wrapper.so, and fall back to
    // first .so for non-CPU mode.
    if (is_wrapper_library(filename)) {
      if (!so_filename.empty() && is_wrapper_library(so_filename)) {
        // Multiple wrapper libraries found - this is a packaging error.
        TORCH_CHECK(
            false,
            "Multiple wrapper shared libraries found in AOTI package for model '",
            model_name,
            "': '",
            so_filename,
            "' and '",
            filename,
            "'. Each model should have exactly one wrapper library.");
      }
      so_filename = filename;
    } else if (so_filename.empty()) {
      // Get the first .so for non Triton CPU mode, where expecting a
      // single .so.
      so_filename = filename;
    }
    // else: auxiliary .so file (kernel.so, launcher.so for Triton CPU),
    // ignore for wrapper selection but still extract or keep the file.
  } else if (extension == ".blob") {
    weight_blob_filename = filename;
  }
}

bool _is_windows_os() {
#ifdef _WIN32
  return true;
#else
  return false;
#endif
}

std::string to_ascii_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

void validate_no_control_or_shell_chars(
    const std::string& value,
    const char* context,
    bool allow_whitespace) {
  for (unsigned char c : value) {
    if (c == '\0' || c == '\r' || c == '\n' || c == 0x7f) {
      TORCH_CHECK(
          false,
          "Invalid control character in AOTI ",
          context,
          ": ",
          value);
    }
    if (c < 0x20 && c != '\t') {
      TORCH_CHECK(
          false,
          "Invalid control character in AOTI ",
          context,
          ": ",
          value);
    }
    if (!allow_whitespace && (c == ' ' || c == '\t')) {
      TORCH_CHECK(
          false,
          "Unexpected whitespace in AOTI ",
          context,
          ": ",
          value);
    }
    switch (c) {
      case ';':
      case '&':
      case '|':
      case '`':
      case '$':
      case '<':
      case '>':
        TORCH_CHECK(
            false,
            "Disallowed shell metacharacter '",
            static_cast<char>(c),
            "' in AOTI ",
            context,
            ": ",
            value);
      default:
        break;
    }
  }
}

bool has_parent_traversal_segment(const std::string& path) {
  std::string unified = path;
  std::replace(unified.begin(), unified.end(), '\\', '/');
  size_t start = 0;
  while (start <= unified.size()) {
    size_t end = unified.find('/', start);
    if (end == std::string::npos) {
      end = unified.size();
    }
    if (unified.compare(start, end - start, "..") == 0) {
      return true;
    }
    start = end + 1;
  }
  return false;
}

void validate_model_name(const std::string& model_name) {
  TORCH_CHECK(!model_name.empty(), "AOTI model_name cannot be empty.");
  for (unsigned char c : model_name) {
    TORCH_CHECK(
        c != '\0' && c != '/' && c != '\\',
        "Invalid AOTI model_name '",
        model_name,
        "': path separators and NUL bytes are not allowed.");
  }
  TORCH_CHECK(
      model_name != "." && model_name != ".." &&
          !has_parent_traversal_segment(model_name),
      "Invalid AOTI model_name '",
      model_name,
      "': traversal segments are not allowed.");
}

std::string resolve_safe_extract_path(
    const std::string& base_dir,
    const std::string& rel_path) {
  TORCH_CHECK(!rel_path.empty(), "Archive entry path cannot be empty.");
  TORCH_CHECK(
      rel_path.find('\0') == std::string::npos,
      "Archive entry path contains NUL byte.");

  // Reject Windows/POSIX backslashes and normalize separators unconditionally so
  // traversal entries such as "..\\.." are caught on all platforms.
  std::string cleaned = rel_path;
  std::replace(cleaned.begin(), cleaned.end(), '\\', '/');
  cleaned = remove_duplicate_separator_of_path(cleaned);

  TORCH_CHECK(
      !cleaned.empty() && cleaned[0] != '/',
      "Archive entry path must be relative: ",
      rel_path);
  TORCH_CHECK(
      !(cleaned.size() >= 2 &&
        std::isalpha(static_cast<unsigned char>(cleaned[0])) &&
        cleaned[1] == ':'),
      "Archive entry path must not contain a drive prefix: ",
      rel_path);

  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= cleaned.size()) {
    size_t end = cleaned.find('/', start);
    if (end == std::string::npos) {
      end = cleaned.size();
    }
    std::string seg = cleaned.substr(start, end - start);
    if (seg == "..") {
      TORCH_CHECK(
          false,
          "Archive entry path contains directory traversal ('..'): ",
          rel_path);
    }
    if (!seg.empty() && seg != ".") {
      parts.push_back(std::move(seg));
    }
    start = end + 1;
  }
  TORCH_CHECK(!parts.empty(), "Archive entry path resolves to empty: ", rel_path);

  std::string safe_rel;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) {
      safe_rel.push_back('/');
    }
    safe_rel += parts[i];
  }

  fs::path base_path =
      fs::path(normalize_path_separator(base_dir)).lexically_normal();
  fs::path target_path = (base_path / fs::path(safe_rel)).lexically_normal();
  std::string base_norm =
      strip_trailing_separator(normalize_path_separator(base_path.string()));
  std::string target_norm =
      strip_trailing_separator(normalize_path_separator(target_path.string()));

  TORCH_CHECK(
      path_starts_with_directory(target_norm, base_norm) &&
          target_norm != base_norm,
      "Archive entry escapes extraction directory: ",
      rel_path);

  return normalize_path_separator(target_path.string());
}

bool is_allowed_compiler_basename(const std::string& raw_base) {
  static const char* const kAllowedCompilers[] = {
      "gcc",
      "g++",
      "cc",
      "c++",
      "clang",
      "clang++",
      "clang-cl",
      "cl",
      "icx",
      "icpx",
      "dpcpp",
      "dpcpp-cl",
      "nvcc",
      "hipcc",
      "emcc",
      "em++",
  };

  std::string base = to_ascii_lower(raw_base);
  if (base.size() > 4 && base.ends_with(".exe")) {
    base.resize(base.size() - 4);
  }

  auto matches_exact = [&](const std::string& candidate) {
    for (const char* allowed : kAllowedCompilers) {
      if (candidate == allowed) {
        return true;
      }
    }
    return false;
  };

  auto matches_name_or_versioned = [&](const std::string& candidate) {
    if (matches_exact(candidate)) {
      return true;
    }
    size_t dash = candidate.rfind('-');
    if (dash != std::string::npos && dash + 1 < candidate.size()) {
      std::string ver = candidate.substr(dash + 1);
      bool all_ver_chars = !ver.empty() &&
          std::isdigit(static_cast<unsigned char>(ver[0])) &&
          std::all_of(ver.begin(), ver.end(), [](unsigned char c) {
            return std::isdigit(c) || c == '.';
          });
      if (all_ver_chars && matches_exact(candidate.substr(0, dash))) {
        return true;
      }
    }
    return false;
  };

  if (matches_name_or_versioned(base)) {
    return true;
  }

  // Allow cross-compiler target-triplet prefixes like x86_64-linux-gnu-g++-12
  size_t pos = 0;
  while ((pos = base.find('-', pos)) != std::string::npos) {
    std::string prefix = base.substr(0, pos);
    std::string suffix = base.substr(pos + 1);
    bool valid_prefix = !prefix.empty() &&
        std::all_of(prefix.begin(), prefix.end(), [](unsigned char c) {
          return std::isalnum(c) || c == '_' || c == '.' || c == '-';
        });
    if (valid_prefix && matches_name_or_versioned(suffix)) {
      return true;
    }
    ++pos;
  }
  return false;
}

void validate_compiler_executable(const std::string& compiler) {
  TORCH_CHECK(!compiler.empty(), "AOTI compiler path cannot be empty.");
  validate_no_control_or_shell_chars(
      compiler, "compiler", /*allow_whitespace=*/false);
  TORCH_CHECK(
      !has_parent_traversal_segment(compiler),
      "AOTI compiler path must not contain '..': ",
      compiler);

  std::string unified = compiler;
  std::replace(unified.begin(), unified.end(), '\\', '/');
  size_t slash = unified.find_last_of('/');
  std::string basename =
      (slash == std::string::npos) ? unified : unified.substr(slash + 1);
  TORCH_CHECK(
      !basename.empty() && is_allowed_compiler_basename(basename),
      "Disallowed AOTI compiler executable: ",
      compiler);
}

void validate_compiler_flag_token(
    const std::string& token,
    const char* context) {
  TORCH_CHECK(!token.empty(), "Empty compiler flag in AOTI ", context);
  validate_no_control_or_shell_chars(
      token, context, /*allow_whitespace=*/false);
  TORCH_CHECK(
      token.front() != '@',
      "Response files ('@...') are not allowed in AOTI ",
      context,
      ": ",
      token);

  std::string stripped = token;
  if (stripped.starts_with("--")) {
    stripped = stripped.substr(2);
  } else if (stripped.starts_with("-") || stripped.starts_with("/")) {
    stripped = stripped.substr(1);
  }
  std::string lower_stripped = to_ascii_lower(stripped);

  auto is_dangerous = [&](const std::string& orig, const std::string& lower) {
    if (lower == "wrapper" || lower == "fplugin" ||
        lower.starts_with("fplugin=") || lower.starts_with("fplugin-arg-") ||
        lower == "specs" || lower.starts_with("specs=") ||
        lower == "plugin" || lower.starts_with("plugin=") ||
        lower == "load" || lower.starts_with("load=")) {
      return true;
    }
    if (orig == "o" || orig.starts_with("o=")) {
      return true;
    }
    if (lower == "fe" || lower == "fo" || lower.starts_with("fe:") ||
        lower.starts_with("fo:") || lower.starts_with("fe/") ||
        lower.starts_with("fo/")) {
      return true;
    }
    return false;
  };

  TORCH_CHECK(
      !is_dangerous(stripped, lower_stripped),
      "Disallowed compiler flag in AOTI ",
      context,
      ": ",
      token);

  if (lower_stripped.starts_with("wl,")) {
    std::string rest = stripped.substr(3);
    size_t start = 0;
    while (start <= rest.size()) {
      size_t comma = rest.find(',', start);
      if (comma == std::string::npos) {
        comma = rest.size();
      }
      std::string item = rest.substr(start, comma - start);
      std::string lower_item = to_ascii_lower(item);
      TORCH_CHECK(
          !item.starts_with("@") && lower_item != "-plugin" &&
              lower_item != "--plugin" && lower_item != "plugin" &&
              !lower_item.starts_with("--plugin=") &&
              !lower_item.starts_with("-plugin="),
          "Disallowed linker flag in AOTI ",
          context,
          ": ",
          token);
      start = comma + 1;
    }
  }
}

std::vector<std::string> split_passthrough_arg(const std::string& raw) {
  validate_no_control_or_shell_chars(
      raw, "passthrough_args", /*allow_whitespace=*/true);
  std::vector<std::string> tokens;
  std::string current;
  bool in_single_quote = false;
  bool in_double_quote = false;
  bool has_token = false;

  for (char c : raw) {
    if (in_single_quote) {
      if (c == '\'') {
        in_single_quote = false;
      } else {
        current.push_back(c);
      }
    } else if (in_double_quote) {
      if (c == '"') {
        in_double_quote = false;
      } else {
        current.push_back(c);
      }
    } else if (c == '\'') {
      in_single_quote = true;
      has_token = true;
    } else if (c == '"') {
      in_double_quote = true;
      has_token = true;
    } else if (c == ' ' || c == '\t') {
      if (has_token || !current.empty()) {
        tokens.push_back(std::move(current));
        current.clear();
        has_token = false;
      }
    } else {
      current.push_back(c);
      has_token = true;
    }
  }

  TORCH_CHECK(
      !in_single_quote && !in_double_quote,
      "Unclosed quote in AOTI passthrough_args: ",
      raw);
  if (has_token || !current.empty()) {
    tokens.push_back(std::move(current));
  }
  return tokens;
}

#ifdef _WIN32
std::string quote_windows_arg(const std::string& arg) {
  if (arg.empty()) {
    return "\"\"";
  }
  if (arg.find_first_of(" \t\"") == std::string::npos) {
    return arg;
  }
  std::string out = "\"";
  size_t backslashes = 0;
  for (char c : arg) {
    if (c == '\\') {
      ++backslashes;
    } else if (c == '"') {
      out.append(backslashes * 2 + 1, '\\');
      out.push_back('"');
      backslashes = 0;
    } else {
      out.append(backslashes, '\\');
      out.push_back(c);
      backslashes = 0;
    }
  }
  out.append(backslashes * 2, '\\');
  out.push_back('"');
  return out;
}
#endif

int run_process_no_shell(const std::vector<std::string>& args) {
  TORCH_CHECK(!args.empty() && !args[0].empty(), "Command argv cannot be empty.");

#ifdef _WIN32
  std::string cmdline;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) {
      cmdline.push_back(' ');
    }
    cmdline += quote_windows_arg(args[i]);
  }
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
  mutable_cmd.push_back('\0');
  BOOL ok = CreateProcessA(
      nullptr,
      mutable_cmd.data(),
      nullptr,
      nullptr,
      FALSE,
      0,
      nullptr,
      nullptr,
      &si,
      &pi);
  TORCH_CHECK(ok, "Failed to launch compiler process: ", args[0]);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD exit_code = 1;
  BOOL got_code = GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  TORCH_CHECK(got_code, "Failed to get exit code for process: ", args[0]);
  return static_cast<int>(exit_code);
#else
  std::vector<std::string> mutable_args = args;
  std::vector<char*> c_args;
  c_args.reserve(mutable_args.size() + 1);
  for (auto& a : mutable_args) {
    c_args.push_back(a.data());
  }
  c_args.push_back(nullptr);

  pid_t pid = -1;
  int rc = posix_spawnp(&pid, c_args[0], nullptr, nullptr, c_args.data(), environ);
  TORCH_CHECK(
      rc == 0,
      "Failed to spawn compiler process '",
      args[0],
      "': ",
      std::strerror(rc));

  int status = 0;
  pid_t wpid = -1;
  do {
    wpid = waitpid(pid, &status, 0);
  } while (wpid == -1 && errno == EINTR);
  TORCH_CHECK(
      wpid == pid,
      "waitpid failed for compiler process '",
      args[0],
      "': ",
      std::strerror(errno));

  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}
} // namespace

namespace torch::inductor {

namespace {
nlohmann::json load_json_file(const std::string& json_path) {
  TORCH_CHECK(fs::exists(json_path), "File not found: ", json_path);

  std::ifstream json_file(json_path);
  TORCH_CHECK(json_file.is_open());
  nlohmann::json json_obj;
  json_file >> json_obj;

  return json_obj;
}

std::tuple<std::vector<std::string>, std::string> get_cpp_compile_command(
    const std::string& arg_filename,
    const std::vector<std::string>& sources,
    const nlohmann::json& compile_options,
    const std::string& output_dir = "") {
  // Construct the validated compiler argv without shell interpolation
  auto filename = normalize_path_separator(arg_filename);

  std::string compiler = compile_options["compiler"].get<std::string>();
  validate_compiler_executable(compiler);
  bool compile_only = compile_options["compile_only"].get<bool>();

  std::vector<std::string> clean_sources;
  clean_sources.reserve(sources.size());
  for (const std::string& source : sources) {
    std::string norm_src = normalize_path_separator(source);
    validate_no_control_or_shell_chars(
        norm_src, "source", /*allow_whitespace=*/true);
    clean_sources.push_back(std::move(norm_src));
  }

  std::string file_ext =
      compile_only ? object_file_ext() : extension_file_ext();
  std::string target_file =
      normalize_path_separator(output_dir + filename + file_ext);
  validate_no_control_or_shell_chars(
      target_file, "target_file", /*allow_whitespace=*/true);

  std::string target_dir = output_dir;
  if (target_dir.empty()) {
    size_t parent_path_idx = filename.find_last_of(k_separator);
    target_dir = (parent_path_idx == std::string::npos)
        ? "."
        : filename.substr(0, parent_path_idx);
  }

  std::vector<std::string> cflags_args;
  for (auto& arg : compile_options["cflags"]) {
    std::string flag_val = arg.get<std::string>();
    validate_compiler_flag_token(flag_val, "cflags");
    // [Windows compiler need it] convert first char arg to std::string, for
    // following plus(+) strings.
    cflags_args.push_back(
        std::string(_is_windows_os() ? "/" : "-") + flag_val);
  }

  std::vector<std::string> definitions_args;
  for (auto& arg : compile_options["definitions"]) {
    std::string def_val = arg.get<std::string>();
    validate_no_control_or_shell_chars(
        def_val, "definitions", /*allow_whitespace=*/true);
    if (_is_windows_os()) {
      definitions_args.push_back("/D" + def_val);
    } else {
      definitions_args.emplace_back("-D");
      definitions_args.push_back(std::move(def_val));
    }
  }

  std::vector<std::string> include_dirs_args;
  for (auto& arg : compile_options["include_dirs"]) {
    std::string dir_val = normalize_path_separator(arg.get<std::string>());
    validate_no_control_or_shell_chars(
        dir_val, "include_dirs", /*allow_whitespace=*/true);
    include_dirs_args.push_back(
        std::string(_is_windows_os() ? "/I" : "-I") + dir_val);
  }

  std::vector<std::string> ldflags_args;
  for (auto& arg : compile_options["ldflags"]) {
    std::string flag_val = arg.get<std::string>();
    validate_compiler_flag_token(flag_val, "ldflags");
    ldflags_args.push_back(
        std::string(_is_windows_os() ? "/" : "-") + flag_val);
  }

  std::vector<std::string> libraries_dirs_args;
  for (auto& arg : compile_options["libraries_dirs"]) {
    std::string lib_dir = normalize_path_separator(arg.get<std::string>());
    validate_no_control_or_shell_chars(
        lib_dir, "libraries_dirs", /*allow_whitespace=*/true);
    if (_is_windows_os()) {
      libraries_dirs_args.push_back("/LIBPATH:" + lib_dir);
    } else {
      libraries_dirs_args.push_back("-L" + lib_dir);
    }
  }

  std::vector<std::string> libraries_args;
  for (auto& arg : compile_options["libraries"]) {
    std::string lib_name = arg.get<std::string>();
    validate_no_control_or_shell_chars(
        lib_name, "libraries", /*allow_whitespace=*/false);
    if (_is_windows_os()) {
      libraries_args.push_back(lib_name + ".lib");
    } else {
      libraries_args.push_back("-l" + lib_name);
    }
  }

  std::vector<std::string> passthrough_parameters_args;
  std::regex script_regex(R"(--script=[^,]*script\.ld)");
  std::string replacement =
      "--script=" + target_dir + k_separator + "script.ld";
  for (auto& arg : compile_options["passthrough_args"]) {
    std::string arg_str =
        std::regex_replace(arg.get<std::string>(), script_regex, replacement);
    for (auto& tok : split_passthrough_arg(arg_str)) {
      validate_compiler_flag_token(tok, "passthrough_args");
      passthrough_parameters_args.push_back(std::move(tok));
    }
  }

  std::vector<std::string> argv;
  argv.push_back(compiler);
  auto append_vec = [&argv](std::vector<std::string>& v) {
    argv.insert(
        argv.end(),
        std::make_move_iterator(v.begin()),
        std::make_move_iterator(v.end()));
  };

  /*
  Format command as python frontend cpp_builder:
  https://github.com/pytorch/pytorch/blob/3ef1bef36c73b4def0e1b71847e27fde1556c0fb/torch/_inductor/cpp_builder.py#L1780-L1790
  https://github.com/pytorch/pytorch/blob/3ef1bef36c73b4def0e1b71847e27fde1556c0fb/torch/_inductor/cpp_builder.py#L1959-L1976
  */
  if (_is_windows_os()) {
    append_vec(include_dirs_args);
    append_vec(definitions_args);
    append_vec(cflags_args);
    append_vec(clean_sources);
    append_vec(passthrough_parameters_args);
    if (compile_only) {
      argv.emplace_back("/c");
      argv.push_back("/Fo" + target_file);
    } else {
      argv.push_back("/Fe" + target_file);
      argv.emplace_back("/LD");
      argv.emplace_back("/link");
      append_vec(libraries_dirs_args);
      append_vec(libraries_args);
      append_vec(ldflags_args);
    }
  } else {
    append_vec(clean_sources);
    append_vec(definitions_args);
    append_vec(cflags_args);
    append_vec(include_dirs_args);
    append_vec(passthrough_parameters_args);
    if (compile_only) {
      argv.emplace_back("-c");
    }
    argv.emplace_back("-o");
    argv.push_back(target_file);
    if (!compile_only) {
      append_vec(ldflags_args);
      append_vec(libraries_args);
      append_vec(libraries_dirs_args);
    }
  }

  return std::make_tuple(std::move(argv), std::move(target_file));
}

std::string compile_so(
    const std::string& cpp_filename,
    std::vector<std::string>& obj_filenames) {
  // Compile the cpp file into a .so

  size_t lastindex = cpp_filename.find_last_of('.');
  std::string filename = cpp_filename.substr(0, lastindex);

  std::string compile_flags_path =
      normalize_path_separator(filename + "_compile_flags.json");
  const nlohmann::json compile_flags = load_json_file(compile_flags_path);

  auto [compile_argv, output_o] =
      get_cpp_compile_command(filename, {cpp_filename}, compile_flags);

  std::string linker_flags_path = normalize_path_separator(
      cpp_filename.substr(0, lastindex) + "_linker_flags.json");
  const nlohmann::json linker_flags = load_json_file(linker_flags_path);

  obj_filenames.push_back(output_o);
  auto [link_argv, output_so] =
      get_cpp_compile_command(filename, obj_filenames, linker_flags);

  // Run the compiler/linker directly without invoking a shell
  TORCH_CHECK(
      run_process_no_shell(compile_argv) == 0, "Failed to compile cpp file.");
  TORCH_CHECK(run_process_no_shell(link_argv) == 0, "Failed to link files.");

  // Move the mmapped weights onto the .so
  std::string serialized_weights_path = filename + "_serialized_weights.bin";
  if (fs::exists(serialized_weights_path)) {
    std::ifstream serialized_weights_file(
        serialized_weights_path, std::ios::binary);
    TORCH_CHECK(
        serialized_weights_file.is_open(),
        "Failed to open serialized weights file");

    std::vector<char> serialized_weights(
        (std::istreambuf_iterator<char>(serialized_weights_file)),
        std::istreambuf_iterator<char>());
    serialized_weights_file.close();

    std::ofstream output_so_file(output_so, std::ios::binary | std::ios::app);
    TORCH_CHECK(output_so_file.is_open(), "Failed to open output .so file");
    // Page align the weights
    std::streampos so_size = output_so_file.tellp();
    std::vector<char> padding(16384 - so_size % 16384, ' ');
    output_so_file.write(
        padding.data(), static_cast<std::streamsize>(padding.size()));
    output_so_file.write(
        serialized_weights.data(),
        static_cast<std::streamsize>(serialized_weights.size()));
    output_so_file.close();
  }

  return output_so;
}

std::unordered_set<std::string> find_model_names(
    const std::vector<std::string>& paths) {
  std::unordered_set<std::string> model_names;

  // Escape the separator if it's backslash (needed for regex)
  std::string sep = k_separator;

  std::string pattern =
      "data" + sep + "aotinductor" + sep + "([^" + sep + "]+)" + sep;
  std::regex re(pattern);

  for (const auto& path : paths) {
    std::smatch match;
    if (std::regex_search(path, match, re) && match.size() > 1) {
      model_names.insert(match[1].str());
    }
  }

  return model_names;
}

void validate_package_device(
    const std::unordered_map<std::string, std::string>& metadata) {
  const auto device_key_iter = metadata.find("AOTI_DEVICE_KEY");
  TORCH_CHECK(
      device_key_iter != metadata.end() && !device_key_iter->second.empty(),
      "No device information found.");

  const std::string& device_key = device_key_iter->second;
  const auto device_type = c10::Device(device_key).type();

  if (!at::accelerator::isAcceleratorExcluded(device_type, at::kPrivateUse1)) {
    return;
  }

#if defined(USE_ROCM)
  const std::string backend_name =
      device_type == at::kCUDA ? "ROCm" : c10::DeviceTypeName(device_type);
#else
  const std::string backend_name = c10::DeviceTypeName(device_type);
#endif

  TORCH_CHECK(
      at::globalContext()
          .getAcceleratorHooksInterface(device_type)
          .isAvailable(),
      "Cannot load AOTInductor package for device '",
      device_key,
      "' because ",
      backend_name,
      " is not available in this process. Check that this host or container "
      "has GPU access, or compile/package the model for CPU.");
}

} // namespace

void AOTIModelPackageLoader::load_metadata(const std::string& cpp_filename) {
  // Parse metadata json file (if it exists) into the metadata_ map
  size_t lastindex = cpp_filename.find_last_of('.');
  std::string metadata_json_path =
      cpp_filename.substr(0, lastindex) + "_metadata.json";

  const nlohmann::json metadata_json_obj = load_json_file(metadata_json_path);

  for (auto& item : metadata_json_obj.items()) {
    metadata_[item.key()] = item.value().get<std::string>();
  }
}

class RAIIMinizArchive {
 public:
  RAIIMinizArchive(const std::string& zip_path) {
    mz_zip_zero_struct(&_zip_archive);
    TORCH_CHECK(
        mz_zip_reader_init_file(
            &_zip_archive, normalize_path_separator(zip_path).c_str(), 0),
        "Failed to initialize zip archive: ",
        mz_zip_get_error_string(mz_zip_get_last_error(&_zip_archive)));
  }
  RAIIMinizArchive(const RAIIMinizArchive&) = delete;
  RAIIMinizArchive& operator=(const RAIIMinizArchive&) = delete;
  RAIIMinizArchive(RAIIMinizArchive&&) noexcept = delete;
  RAIIMinizArchive& operator=(RAIIMinizArchive&&) noexcept = delete;
  ~RAIIMinizArchive() {
    // Unconditionally close the file.  We can't handle any errors here without
    // terminating the program.
    mz_zip_reader_end(&_zip_archive);
  }

  std::vector<std::string> get_filenames() {
    const unsigned num_zip_files{mz_zip_reader_get_num_files(&_zip_archive)};
    std::vector<std::string> zip_filenames{};
    zip_filenames.reserve(num_zip_files);

    for (const auto i : c10::irange(num_zip_files)) {
      // filename_buf_size == 0 returns the filename length, including null
      // terminator
      const auto zip_filename_len{
          mz_zip_reader_get_filename(&_zip_archive, i, nullptr, 0)};
      TORCH_CHECK(
          zip_filename_len, "Failed to read zip filename length at index ", i);

      // std::string implicitly appends a character for the null terminator
      std::string zip_filename(zip_filename_len - 1, '\0');
      TORCH_CHECK(
          mz_zip_reader_get_filename(
              &_zip_archive, i, zip_filename.data(), zip_filename_len),
          "Failed to read zip filename at index ",
          i);

      zip_filenames.emplace_back(std::move(zip_filename));
    }

    return zip_filenames;
  }

  void extract_file(
      const std::string& zip_filename,
      const std::string& dest_filename) {
    // Can't normalize_path_separator zip_filename, as it is zip index.
    std::string path_dest_filename = normalize_path_separator(dest_filename);
    if (!mz_zip_reader_extract_file_to_file(
            &_zip_archive,
            zip_filename.c_str(),
            path_dest_filename.c_str(),
            0)) {
#ifdef _WIN32
      DWORD dwErrCode = GetLastError();
      TORCH_CHECK(
          false,
          "Failed to extract zip file ",
          zip_filename,
          " to destination file ",
          path_dest_filename,
          ", error code: ",
          dwErrCode,
          " mz_zip error string: ",
          mz_zip_get_error_string(mz_zip_get_last_error(&_zip_archive)));
#else
      TORCH_CHECK(
          false,
          "Failed to extract zip file ",
          zip_filename,
          " to destination file ",
          path_dest_filename,
          ", mz_zip error string: ",
          mz_zip_get_error_string(mz_zip_get_last_error(&_zip_archive)));
#endif
    }
  }

 private:
  mz_zip_archive _zip_archive{};
};

std::unordered_map<std::string, std::string> AOTIModelPackageLoader::
    load_metadata_from_package(
        const std::string& model_package_path,
        const std::string& model_name) {
  validate_model_name(model_name);
  const std::string metadata_suffix = "wrapper_metadata.json";
  const bool is_directory_mode = fs::is_directory(model_package_path);

  std::vector<std::string> found_filenames;
  std::string metadata_path;
  std::string model_directory;

  if (is_directory_mode) {
    std::string root_dir =
        strip_trailing_separator(normalize_path_separator(model_package_path));
    list_files_recursive(root_dir, found_filenames);
    TORCH_CHECK(
        !found_filenames.empty(),
        "Shared model directory is empty: ",
        root_dir);

    std::string file_prefix;
    std::string rel_model_path_suffix = std::string("data") + k_separator +
        "aotinductor" + k_separator + model_name + k_separator;
    std::string root_with_sep = append_separator_if_needed(root_dir);
    for (const auto& path : found_filenames) {
      size_t pos = path.find(rel_model_path_suffix);
      if (pos != std::string::npos && path.starts_with(root_with_sep) &&
          pos >= root_with_sep.length()) {
        if (pos > root_with_sep.length()) {
          file_prefix =
              path.substr(root_with_sep.length(), pos - root_with_sep.length());
        }
        break;
      }
    }

    model_directory = normalize_path_separator(
        file_prefix + "data" + k_separator + "aotinductor" + k_separator +
        model_name);
    std::string search_model_dir =
        normalize_path_separator(root_dir + k_separator + model_directory);

    for (const auto& cur_filename : found_filenames) {
      if (path_starts_with_directory(cur_filename, search_model_dir) &&
          cur_filename.ends_with(metadata_suffix)) {
        metadata_path = cur_filename;
        break;
      }
    }
  } else {
    // Open the zip archive.
    RAIIMinizArchive zip_archive{model_package_path};
    found_filenames = zip_archive.get_filenames();
    TORCH_CHECK(!found_filenames.empty(), "No files found in zip archive.");

    std::string file_prefix = detect_file_prefix(found_filenames);
    model_directory = normalize_path_separator(
        file_prefix + "data" + k_separator + "aotinductor" + k_separator +
        model_name);

    std::string metadata_filename;
    for (auto const& zip_filename_str : found_filenames) {
      auto cur_filename = normalize_path_separator(zip_filename_str);
      if (path_starts_with_directory(cur_filename, model_directory) &&
          cur_filename.ends_with(metadata_suffix)) {
        metadata_filename = zip_filename_str;
        break;
      }
    }

    if (!metadata_filename.empty()) {
      // Create temporary directory for extraction
      std::string temp_dir = normalize_path_separator(create_temp_dir());
      std::string output_path_str =
          resolve_safe_extract_path(temp_dir, metadata_filename);

      // Create the parent directory if it doesn't exist
      size_t parent_path_idx = output_path_str.find_last_of(k_separator);
      TORCH_CHECK(
          parent_path_idx != std::string::npos,
          "Failed to find parent path in " + output_path_str);
      std::string parent_path = output_path_str.substr(0, parent_path_idx);
      std::error_code mkdir_ec;
      TORCH_CHECK(
          fs::create_directories(parent_path, mkdir_ec) || !mkdir_ec,
          "Failed to create directory ",
          parent_path,
          ": ",
          mkdir_ec.message());

      LOG(INFO) << "Extract file: " << metadata_filename << " to "
                << output_path_str;
      zip_archive.extract_file(metadata_filename, output_path_str);
      metadata_path = output_path_str;

      // Clean up temporary directory after metadata is parsed.
      const nlohmann::json metadata_json_obj = load_json_file(metadata_path);
      std::unordered_map<std::string, std::string> metadata;
      for (auto& item : metadata_json_obj.items()) {
        metadata[item.key()] = item.value().get<std::string>();
      }
      std::error_code remove_ec;
      fs::remove_all(temp_dir, remove_ec);
      if (remove_ec) {
        LOG(WARNING) << "Failed to remove temporary directory " << temp_dir
                     << ": " << remove_ec.message();
      }
      return metadata;
    }
  }

  if (metadata_path.empty()) {
    std::string found_filenames_str;
    for (const std::string& filename : found_filenames) {
      found_filenames_str += filename + "\n";
    }
    std::string model_names_str;
    for (const std::string& model_name_tmp :
         find_model_names(found_filenames)) {
      model_names_str += model_name_tmp + "\n";
    }

    TORCH_CHECK(
        false,
        "Failed to find wrapper metadata for model '",
        model_name,
        "' in the ",
        (is_directory_mode ? "directory" : "zip archive"),
        ".\n\nAvailable models:\n",
        model_names_str,
        "\n\nTo load a specific model, please provide its name using the `model_name` parameter when calling AOTIModelPackageLoader() or torch._inductor.package.load_package.\n\n",
        "The following files were found:\n",
        found_filenames_str);
  }

  // Parse the metadata json file
  const nlohmann::json metadata_json_obj = load_json_file(metadata_path);

  std::unordered_map<std::string, std::string> metadata;
  for (auto& item : metadata_json_obj.items()) {
    metadata[item.key()] = item.value().get<std::string>();
  }

  return metadata;
}

// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
AOTIModelPackageLoader::AOTIModelPackageLoader(
    const std::string& model_package_path,
    const std::string& model_name,
    const bool run_single_threaded,
    const size_t num_runners,
    const c10::DeviceIndex device_index,
    const bool use_stream_affinity)
    : runner_(nullptr), metadata_{} {
  validate_model_name(model_name);
  validate_stream_affinity_configuration(
      run_single_threaded, use_stream_affinity);
  if (run_single_threaded) {
    TORCH_CHECK(
        num_runners == 1,
        "num_runners must be 1 when run_single_threaded is true");
  } else {
    TORCH_CHECK(
        num_runners >= 1,
        "num_runners must be >=1 when run_single_threaded is false");
  }

  std::string so_filename;
  std::string cpp_filename;
  std::string weight_blob_filename;
  std::vector<std::string> obj_filenames;
  std::string file_prefix; // zip prefix (can be empty in shared directory mode)

  std::vector<std::string> found_filenames;
  std::string model_directory;

  if (fs::is_directory(model_package_path)) {
    is_directory_ = true;
    temp_dir_ =
        strip_trailing_separator(normalize_path_separator(model_package_path));

    list_files_recursive(temp_dir_, found_filenames);
    TORCH_CHECK(
        !found_filenames.empty(),
        "Shared model directory is empty: ",
        temp_dir_);

    // model_directory should be relative to temp_dir_ to be consistent with zip
    // mode and correct calculation of cubin_dir later.

    // Attempt to detect prefix (e.g. if the directory contains a subdirectory
    // structure).
    // We look for "data/aotinductor/<model_name>/" in the found files.
    std::string rel_model_path_suffix = std::string("data") + k_separator +
        "aotinductor" + k_separator + model_name + k_separator;
    std::string temp_dir_with_sep = append_separator_if_needed(temp_dir_);
    for (const auto& path : found_filenames) {
      size_t pos = path.find(rel_model_path_suffix);
      if (pos != std::string::npos && path.starts_with(temp_dir_with_sep) &&
          pos >= temp_dir_with_sep.length()) {
        if (pos > temp_dir_with_sep.length()) {
          file_prefix = path.substr(
              temp_dir_with_sep.length(), pos - temp_dir_with_sep.length());
        }
        break;
      }
    }

    model_directory = normalize_path_separator(
        file_prefix + "data" + k_separator + "aotinductor" + k_separator +
        model_name);

    // Use absolute paths for matching
    std::string search_model_dir =
        normalize_path_separator(temp_dir_ + k_separator + model_directory);
    std::string search_const_dir = normalize_path_separator(
        temp_dir_ + k_separator + file_prefix + "data" + k_separator +
        "constants");

    for (auto const& cur_filename : found_filenames) {
      if (path_starts_with_directory(cur_filename, search_model_dir) ||
          path_starts_with_directory(cur_filename, search_const_dir)) {
        categorize_model_file(
            cur_filename,
            model_name,
            cpp_filename,
            obj_filenames,
            so_filename,
            weight_blob_filename);
      }
    }

  } else {
    // Extract all files within the zipfile to a temporary directory
    is_directory_ = false;
    RAIIMinizArchive zip_archive{model_package_path};
    auto zip_filenames = zip_archive.get_filenames();
    TORCH_CHECK(!zip_filenames.empty(), "No files found in zip archive.");
    found_filenames = zip_filenames;

    // All the paths are prepended with a tmp/ directory. We need to find the
    // prefix.
    file_prefix = detect_file_prefix(found_filenames);
    if (file_prefix.empty()) {
      LOG(WARNING)
          << "You are using an outdated version of the pt2 archive which do not have a prefix in front of each filename. Example: \n"
          << found_filenames[0]
          << (found_filenames.size() >= 2 ? "\n" + found_filenames[1] : "");
    }

    temp_dir_ = normalize_path_separator(create_temp_dir());

    model_directory = normalize_path_separator(
        file_prefix + "data" + k_separator + "aotinductor" + k_separator +
        model_name);
    std::string const_directory = normalize_path_separator(
        file_prefix + "data" + k_separator + "constants");

    // zip_filename_str can't be normalize_path_separator, because it should be
    // as index for mz_zip_reader_extract_file_to_file.
    for (auto const& zip_filename_str : found_filenames) {
      auto cur_filename = normalize_path_separator(zip_filename_str);
      // Only compile files in the specified model directory
      if (path_starts_with_directory(cur_filename, model_directory) ||
          path_starts_with_directory(cur_filename, const_directory)) {
        std::string output_file_path;

        if (path_starts_with_directory(cur_filename, model_directory)) {
          output_file_path =
              resolve_safe_extract_path(temp_dir_, cur_filename);
        } else { // startsWith(zip_filename_str, const_directory)
          // Extract constants to the same directory as the rest of the files
          // to be consistent with internal implementation
          size_t lastSlash = cur_filename.find_last_of(k_separator);
          std::string filename = cur_filename;
          if (lastSlash != std::string::npos) {
            filename = cur_filename.substr(lastSlash + 1);
          }
          TORCH_CHECK(
              !filename.empty() && filename != "." && filename != "..",
              "Invalid constant filename in archive: ",
              zip_filename_str);
          output_file_path = resolve_safe_extract_path(
              temp_dir_, model_directory + k_separator + filename);
        }

        LOG(INFO) << "Extract file: " << zip_filename_str << " to "
                  << output_file_path;

        // Create the parent directory if it doesn't exist
        size_t parent_path_idx = output_file_path.find_last_of(k_separator);
        TORCH_CHECK(
            parent_path_idx != std::string::npos,
            "Failed to find parent path in " + output_file_path);

        std::string parent_path = output_file_path.substr(0, parent_path_idx);
        std::error_code mkdir_ec;
        TORCH_CHECK(
            fs::create_directories(parent_path, mkdir_ec) || !mkdir_ec,
            "Failed to create directory ",
            parent_path,
            ": ",
            mkdir_ec.message());

        // Extracts file to the temp directory
        zip_archive.extract_file(zip_filename_str, output_file_path);

        // Save the file for bookkeeping
        categorize_model_file(
            output_file_path,
            model_name,
            cpp_filename,
            obj_filenames,
            so_filename,
            weight_blob_filename);
      }
    }
  }

  if (cpp_filename.empty() && so_filename.empty()) {
    std::string found_filenames_str;
    for (const std::string& filename : found_filenames) {
      found_filenames_str += filename + "\n";
    }
    std::string model_names_str;
    for (const std::string& model_name_tmp :
         find_model_names(found_filenames)) {
      model_names_str += model_name_tmp + "\n";
    }

    TORCH_CHECK(
        false,
        "Failed to find a generated cpp file or so file for model '",
        model_name,
        "' in the ",
        (is_directory_ ? "directory" : "zip archive"),
        ".\n\nAvailable models:\n",
        model_names_str,
        "\n\nTo load a specific model, please provide its name using the `model_name` parameter when calling AOTIModelPackageLoader() or torch._inductor.package.load_package.\n\n",
        "The following files were found:\n",
        found_filenames_str);
  }

  // Load metadata which can be queried by user and validated before compiling
  // source-only packages or constructing the device-specific runner.
  load_metadata(!cpp_filename.empty() ? cpp_filename : so_filename);
  validate_package_device(metadata_);

  // Compile the .so
  std::string so_path = !so_filename.empty()
      ? so_filename
      : compile_so(cpp_filename, obj_filenames);

  // Construct the runner depending on the device information
  std::string device_key = metadata_["AOTI_DEVICE_KEY"];

  std::unordered_map<std::string, CreateAOTIModelRunnerFunc>
      registered_aoti_runner = getAOTIModelRunnerRegistry();

  TORCH_CHECK(
      registered_aoti_runner.find(device_key) != registered_aoti_runner.end(),
      "Unsupported device key found: ",
      device_key);

  c10::Device device = c10::Device(device_key);
  device.set_index(device_index);

  std::string cubin_dir = temp_dir_ + k_separator + model_directory;
  runner_ = registered_aoti_runner[device_key](
      so_path, num_runners, device.str(), cubin_dir, run_single_threaded);

  if (!weight_blob_filename.empty()) {
    runner_->update_constant_buffer_from_blob(weight_blob_filename);
  }

  // Keep old model packages loadable unless the caller explicitly requests
  // the optional runtime symbol introduced with stream affinity.
  if (use_stream_affinity) {
    runner_->set_use_stream_affinity(true);
  }
}

AOTIModelPackageLoader::~AOTIModelPackageLoader() {
  // Clean up the temporary directory
  if (!temp_dir_.empty() && !is_directory_) {
    // Windows cannot delete a loaded DLL, so unload the model library first.
    runner_.reset();
    std::error_code remove_ec;
    fs::remove_all(temp_dir_, remove_ec);
    if (remove_ec) {
      LOG(WARNING) << "Failed to remove temporary directory " << temp_dir_
                   << ": " << remove_ec.message();
    }
  }
}

AOTIModelContainerRunner* AOTIModelPackageLoader::get_runner() {
  return runner_.get();
}

std::vector<at::Tensor> AOTIModelPackageLoader::run(
    const std::vector<at::Tensor>& inputs,
    void* stream_handle) {
  return runner_->run(inputs, stream_handle);
}

std::vector<at::Tensor> AOTIModelPackageLoader::boxed_run(
    // NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
    std::vector<at::Tensor>&& inputs,
    void* stream_handle) {
  return runner_->boxed_run(std::move(inputs), stream_handle);
}

std::vector<at::Tensor> AOTIModelPackageLoader::run_with_lazy_cuda_graphs(
    const std::vector<at::Tensor>& inputs,
    void* stream_handle) {
  return runner_->run_with_lazy_cuda_graphs(inputs, stream_handle);
}

std::unordered_map<std::string, std::string> AOTIModelPackageLoader::
    get_metadata() {
  return metadata_;
}

std::vector<std::string> AOTIModelPackageLoader::get_call_spec() {
  return runner_->get_call_spec();
}

void AOTIModelPackageLoader::load_constants(
    std::unordered_map<std::string, at::Tensor>& constants_map,
    bool use_inactive,
    bool check_full_update,
    bool user_managed,
    bool allow_h2d_copy) {
  TORCH_CHECK(
      !(allow_h2d_copy && user_managed),
      "load_constants: allow_h2d_copy is not supported with user_managed");
  std::unordered_map<std::string, std::string> constant_name_to_fqn =
      runner_->getConstantNamesToOriginalFQNs();
  std::unordered_map<std::string, std::string> fqn_to_constant_name;
  fqn_to_constant_name.reserve(constant_name_to_fqn.size());
  for (const auto& it : constant_name_to_fqn) {
    fqn_to_constant_name.emplace(it.second, it.first);
  }

  std::unordered_map<std::string, at::Tensor> updated_constants_map;
  updated_constants_map.reserve(constants_map.size());
  for (const auto& it : constants_map) {
    if (auto fqn_it = fqn_to_constant_name.find(it.first);
        fqn_it != fqn_to_constant_name.end()) {
      updated_constants_map.emplace(fqn_it->second, it.second);
    } else {
      TORCH_CHECK(false, "Constant not found: ", it.first);
    }
  }

  if (allow_h2d_copy) {
    return runner_->update_constant_buffer_from_cpu(
        updated_constants_map, use_inactive, check_full_update);
  }
  return runner_->update_constant_buffer(
      updated_constants_map, use_inactive, check_full_update, user_managed);
}

std::vector<std::string> AOTIModelPackageLoader::get_constant_fqns() {
  std::unordered_map<std::string, std::string> constant_name_to_fqn =
      runner_->getConstantNamesToOriginalFQNs();
  std::vector<std::string> constant_fqns;
  constant_fqns.reserve(constant_name_to_fqn.size());
  for (const auto& it : constant_name_to_fqn) {
    constant_fqns.push_back(it.second);
  }
  return constant_fqns;
}

void AOTIModelPackageLoader::update_constant_buffer(
    std::unordered_map<std::string, at::Tensor>& tensor_map,
    bool use_inactive,
    bool validate_full_updates,
    bool user_managed) {
  runner_->update_constant_buffer(
      tensor_map, use_inactive, validate_full_updates, user_managed);
}
} // namespace torch::inductor
#endif
