// Slang and shaderc in this process, loaded by path. Nothing is linked or installed.
#include <windows.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "slang.h"
#include "slang-com-ptr.h"
#include "shaderc/shaderc.h"
using Slang::ComPtr;

struct Out { unsigned char* data; size_t size; char* text; };
static char* dup(const std::string& s) { char* p = (char*)malloc(s.size() + 1); memcpy(p, s.c_str(), s.size() + 1); return p; }
static Out good(const void* d, size_t n, const std::string& t) { auto* p = (unsigned char*)malloc(n); memcpy(p, d, n); return {p, n, dup(t)}; }

extern "C" void out_free(Out o) { free(o.data); free(o.text); }

extern "C" void* slang_open(const char* dll) {
    HMODULE m = LoadLibraryExA(dll, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!m) return nullptr;
    auto f = (SlangResult(*)(const SlangGlobalSessionDesc*, slang::IGlobalSession**))GetProcAddress(m, "slang_createGlobalSession2");
    slang::IGlobalSession* g = nullptr;
    SlangGlobalSessionDesc d = {};
    if (!f || SLANG_FAILED(f(&d, &g))) return nullptr;
    return g;
}

// names/values: n macros. opt: 0 none, 1 default, 2 high. precompiled: also write the module here (or null).
extern "C" Out slang_build(void* global, const char* dir, const char* module, const char** names, const char** values, int n, int opt, const char* saveModule) {
    auto* g = (slang::IGlobalSession*)global;
    std::vector<slang::PreprocessorMacroDesc> macros;
    for (int i = 0; i < n; i++) macros.push_back({names[i], values[i]});
    slang::CompilerOptionEntry o[2] = {};
    o[0].name = slang::CompilerOptionName::VulkanUseEntryPointName; o[0].value.intValue0 = 1;
    o[1].name = slang::CompilerOptionName::Optimization; o[1].value.intValue0 = opt;
    slang::TargetDesc t = {};
    t.format = SLANG_SPIRV; t.profile = g->findProfile("spirv_1_5");
    slang::SessionDesc sd = {};
    sd.targets = &t; sd.targetCount = 1;
    sd.searchPaths = &dir; sd.searchPathCount = 1;
    sd.preprocessorMacros = macros.data(); sd.preprocessorMacroCount = n;
    sd.compilerOptionEntries = o; sd.compilerOptionEntryCount = 2;
    std::string log;
    ComPtr<slang::IBlob> diag;
    auto note = [&] { if (diag) log.append((const char*)diag->getBufferPointer(), diag->getBufferSize()); diag = nullptr; };
    ComPtr<slang::ISession> s;
    if (SLANG_FAILED(g->createSession(sd, s.writeRef()))) return {nullptr, 0, dup("no session")};
    slang::IModule* m = s->loadModule(module, diag.writeRef()); note();
    if (!m) return {nullptr, 0, dup(log)};
    if (saveModule) m->writeToFile(saveModule);
    std::vector<ComPtr<slang::IEntryPoint>> eps(m->getDefinedEntryPointCount());
    std::vector<slang::IComponentType*> parts{m};
    for (size_t i = 0; i < eps.size(); i++) { m->getDefinedEntryPoint((SlangInt32)i, eps[i].writeRef()); parts.push_back(eps[i]); }
    ComPtr<slang::IComponentType> all, linked;
    s->createCompositeComponentType(parts.data(), parts.size(), all.writeRef(), diag.writeRef()); note();
    if (!all) return {nullptr, 0, dup(log)};
    all->link(linked.writeRef(), diag.writeRef()); note();
    if (!linked) return {nullptr, 0, dup(log)};
    ComPtr<slang::IBlob> code;
    linked->getTargetCode(0, code.writeRef(), diag.writeRef()); note();
    if (!code) return {nullptr, 0, dup(log)};
    return good(code->getBufferPointer(), code->getBufferSize(), log);
}

// ---- shaderc
#define F(name) static decltype(&name) p_##name;
#define ALL(X) X(shaderc_compiler_initialize) X(shaderc_compile_options_initialize) X(shaderc_compile_options_add_macro_definition) \
  X(shaderc_compile_options_set_optimization_level) X(shaderc_compile_options_set_target_env) X(shaderc_compile_options_set_target_spirv) \
  X(shaderc_compile_options_set_include_callbacks) X(shaderc_compile_into_spv) X(shaderc_result_get_compilation_status) \
  X(shaderc_result_get_error_message) X(shaderc_result_get_bytes) X(shaderc_result_get_length) X(shaderc_result_release) X(shaderc_compile_options_release)
ALL(F)
static bool readAll(const std::string& path, std::string& s) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
    char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) s.append(b, k); fclose(f); return true;
}
struct Inc { std::string name, text; shaderc_include_result r; };
static shaderc_include_result* incOpen(void* u, const char* want, int, const char*, size_t) {
    auto* i = new Inc; i->name = std::string((const char*)u) + "/" + want;
    if (!readAll(i->name, i->text)) { i->text = "cannot open " + i->name; i->name = ""; }
    i->r = {i->name.c_str(), i->name.size(), i->text.c_str(), i->text.size(), i}; return &i->r;
}
static void incClose(void*, shaderc_include_result* r) { delete (Inc*)r->user_data; }
extern "C" void* shaderc_open(const char* dll) {
    HMODULE m = LoadLibraryA(dll); if (!m) return nullptr;
#define G(name) p_##name = (decltype(p_##name))GetProcAddress(m, #name); if (!p_##name) return nullptr;
    ALL(G)
    return p_shaderc_compiler_initialize();
}
extern "C" Out shaderc_build(void* c, const char* dir, const char* file, const char** names, const char** values, int n, int opt) {
    std::string path = std::string(dir) + "/" + file, src;
    if (!readAll(path, src)) return {nullptr, 0, dup("cannot open " + path)};
    auto o = p_shaderc_compile_options_initialize();
    for (int i = 0; i < n; i++) p_shaderc_compile_options_add_macro_definition(o, names[i], strlen(names[i]), values[i], strlen(values[i]));
    p_shaderc_compile_options_set_optimization_level(o, opt ? shaderc_optimization_level_performance : shaderc_optimization_level_zero);
    p_shaderc_compile_options_set_target_env(o, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
    p_shaderc_compile_options_set_target_spirv(o, shaderc_spirv_version_1_5);
    p_shaderc_compile_options_set_include_callbacks(o, incOpen, incClose, (void*)dir);
    auto r = p_shaderc_compile_into_spv((shaderc_compiler_t)c, src.data(), src.size(), shaderc_compute_shader, path.c_str(), "main", o);
    std::string log = p_shaderc_result_get_error_message(r);
    Out out = p_shaderc_result_get_compilation_status(r) == shaderc_compilation_status_success
        ? good(p_shaderc_result_get_bytes(r), p_shaderc_result_get_length(r), log) : Out{nullptr, 0, dup(log)};
    p_shaderc_result_release(r); p_shaderc_compile_options_release(o);
    return out;
}
