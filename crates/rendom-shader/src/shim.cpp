// The bridge between Rust and Slang's C++ interface. The library is loaded by path; nothing is linked or installed.
// Every file Slang wants goes through a Rust function, so Rust knows each file a shader depends on, and can hand out
// generated text under a name.
#ifndef _WIN32
#error "RENDOM loads Slang on Windows only so far. Next step: add dlopen/dlsym to rendom_slang_open in src/shim.cpp."
#endif
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "slang.h"
#include "slang-com-ptr.h"
using Slang::ComPtr;

typedef void (*Emit)(void* user, int what, const void* data, size_t size);
// Returns 1 and sets data and size when the file exists. The bytes stay valid until the compile ends.
typedef int (*Load)(void* user, const char* path, const void** data, size_t* size);

// The one function of the reflection interface that is not behind a virtual call; looked up when the library opens.
static SlangResult (*reflectionToJson)(SlangReflection*, SlangCompileRequest*, ISlangBlob**) = nullptr;

enum What { SPIRV = 0, DIAGNOSTICS = 1, REFLECTION = 2, FAILURE = 3, METAL = 4 };

namespace {
struct Blob final : ISlangBlob {
    std::atomic<uint32_t> count{1};
    std::string bytes;
    Blob(const void* p, size_t n) : bytes((const char*)p, n) {}
    SLANG_NO_THROW SlangResult SLANG_MCALL queryInterface(SlangUUID const& id, void** out) override {
        if (id == ISlangUnknown::getTypeGuid() || id == ISlangBlob::getTypeGuid()) { addRef(); *out = static_cast<ISlangBlob*>(this); return SLANG_OK; }
        *out = nullptr;
        return SLANG_E_NO_INTERFACE;
    }
    SLANG_NO_THROW uint32_t SLANG_MCALL addRef() override { return ++count; }
    SLANG_NO_THROW uint32_t SLANG_MCALL release() override { uint32_t n = --count; if (!n) delete this; return n; }
    SLANG_NO_THROW void const* SLANG_MCALL getBufferPointer() override { return bytes.data(); }
    SLANG_NO_THROW size_t SLANG_MCALL getBufferSize() override { return bytes.size(); }
};

// Lives on the stack of one compile, longer than the session that uses it: counting references is not needed.
struct Files final : ISlangFileSystem {
    void* user;
    Load load;
    Files(void* u, Load l) : user(u), load(l) {}
    void* find(SlangUUID const& id) {
        if (id == ISlangUnknown::getTypeGuid() || id == ISlangCastable::getTypeGuid() || id == ISlangFileSystem::getTypeGuid()) return static_cast<ISlangFileSystem*>(this);
        return nullptr;
    }
    SLANG_NO_THROW SlangResult SLANG_MCALL queryInterface(SlangUUID const& id, void** out) override { *out = find(id); return *out ? SLANG_OK : SLANG_E_NO_INTERFACE; }
    SLANG_NO_THROW uint32_t SLANG_MCALL addRef() override { return 1; }
    SLANG_NO_THROW uint32_t SLANG_MCALL release() override { return 1; }
    SLANG_NO_THROW void* SLANG_MCALL castAs(SlangUUID const& id) override { return find(id); }
    SLANG_NO_THROW SlangResult SLANG_MCALL loadFile(char const* path, ISlangBlob** out) override {
        const void* data = nullptr;
        size_t size = 0;
        *out = nullptr;
        if (!load(user, path, &data, &size)) return SLANG_E_NOT_FOUND;
        // nothing may be thrown through Slang
        try { *out = new Blob(data, size); } catch (...) { return SLANG_E_OUT_OF_MEMORY; }
        return SLANG_OK;
    }
};

slang::CompilerOptionEntry number(slang::CompilerOptionName name, int value) {
    slang::CompilerOptionEntry e = {};
    e.name = name;
    e.value.kind = slang::CompilerOptionValueKind::Int;
    e.value.intValue0 = value;
    return e;
}
}  // namespace

// The library of the open sessions, all of one release. It is let go with the last of them.
static std::mutex opening;
static HMODULE library = nullptr;
static int sessions = 0;

static void let_go() {
    if (sessions > 0) return;
    reflectionToJson = nullptr;
    if (library) FreeLibrary(library);
    library = nullptr;
}

extern "C" void rendom_slang_close(void* g) {
    std::lock_guard<std::mutex> alone(opening);
    if (g) {
        ((slang::IGlobalSession*)g)->release();
        sessions--;
    }
    let_go();
}

extern "C" void* rendom_slang_open(const wchar_t* dll) {
    SlangResult(*make)(const SlangGlobalSessionDesc*, slang::IGlobalSession**) = nullptr;
    {
        std::lock_guard<std::mutex> alone(opening);
        if (!library) library = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!library) return nullptr;
        make = (SlangResult(*)(const SlangGlobalSessionDesc*, slang::IGlobalSession**))GetProcAddress(library, "slang_createGlobalSession2");
        reflectionToJson = (decltype(reflectionToJson))GetProcAddress(library, "spReflection_ToJson");
        if (!make || !reflectionToJson) {
            let_go();
            return nullptr;
        }
        // Keep the DLL loaded while constructing the global session outside the mutex.
        sessions++;
    }
    slang::IGlobalSession* g = nullptr;
    SlangGlobalSessionDesc d = {};
    if (SLANG_FAILED(make(&d, &g))) {
        if (g) g->release();
        std::lock_guard<std::mutex> alone(opening);
        sessions--;
        let_go();
        return nullptr;
    }
    return g;
}

extern "C" const char* rendom_slang_version(void* g) { return ((slang::IGlobalSession*)g)->getBuildTagString(); }

struct Request {
    const char* name;
    const char* path;
    const char* text;
    const char* entry;
    const char* const* dirs;
    size_t dirCount;
    const char* const* defines;  // name, value, name, value ...
    size_t defineCount;
    int optimize;
    int debug;
    int stage;
    int metal;
    void* user;
    Load load;
    Emit emit;
};

static int compile(void* global, const Request* r) {
    auto* g = (slang::IGlobalSession*)global;
    std::vector<slang::PreprocessorMacroDesc> macros;
    macros.reserve(r->defineCount);
    for (size_t i = 0; i < r->defineCount; i++) macros.push_back({r->defines[2 * i], r->defines[2 * i + 1]});
    using N = slang::CompilerOptionName;
    std::vector<slang::CompilerOptionEntry> o = {
        number(N::VulkanUseEntryPointName, 1),
        number(N::Optimization, r->optimize),
        number(N::DebugInformation, r->debug),
        // The driver keeps two builds of a kernel and changes from one to the other while it draws. Left free to join
        // multiply and add, they round differently, and then the same frame is not the same to the bit.
        number(N::FloatingPointMode, SLANG_FLOATING_POINT_MODE_PRECISE),
        number(N::GLSLForceScalarLayout, 1),      // structures lie in memory as in C and Rust
        number(N::DefaultImageFormatUnknown, 1),  // the format of an image is decided by the engine, not guessed from the type
        number(N::EnableMachineReadableDiagnostics, 1),
        number(N::DiagnosticColor, SLANG_DIAGNOSTIC_COLOR_NEVER),
    };
    if (r->metal) {
        o = {
            number(N::Optimization, r->optimize),
            number(N::DebugInformation, r->debug),
            number(N::FloatingPointMode, SLANG_FLOATING_POINT_MODE_PRECISE),
            number(N::ZeroInitialize, 1),
            number(N::EnableMachineReadableDiagnostics, 1),
            number(N::DiagnosticColor, SLANG_DIAGNOSTIC_COLOR_NEVER),
        };
    }
    Files files(r->user, r->load);
    slang::TargetDesc t = {};
    t.format = r->metal ? SLANG_METAL : SLANG_SPIRV;
    if (!r->metal) t.profile = g->findProfile("spirv_1_6");
    t.compilerOptionEntries = o.data();
    t.compilerOptionEntryCount = (uint32_t)o.size();
    slang::SessionDesc sd = {};
    sd.targets = &t;
    sd.targetCount = 1;
    sd.searchPaths = r->dirs;
    sd.searchPathCount = (SlangInt)r->dirCount;
    sd.preprocessorMacros = macros.data();
    sd.preprocessorMacroCount = (SlangInt)macros.size();
    sd.compilerOptionEntries = o.data();
    sd.compilerOptionEntryCount = (uint32_t)o.size();
    sd.fileSystem = &files;

    ComPtr<slang::IBlob> diag;
    auto note = [&] {
        if (diag) r->emit(r->user, DIAGNOSTICS, diag->getBufferPointer(), diag->getBufferSize());
        diag = nullptr;
    };
    auto fail = [&](const char* step) { r->emit(r->user, FAILURE, step, strlen(step)); return 0; };

    ComPtr<slang::ISession> s;
    if (SLANG_FAILED(g->createSession(sd, s.writeRef()))) return fail("create a session");
    slang::IModule* m = s->loadModuleFromSourceString(r->name, r->path, r->text, diag.writeRef());
    note();
    if (!m) return fail("read the source");
    ComPtr<slang::IEntryPoint> entry;
    SlangStage stage = r->stage == 1 ? SLANG_STAGE_VERTEX
                     : r->stage == 2 ? SLANG_STAGE_FRAGMENT
                                     : SLANG_STAGE_COMPUTE;
    m->findAndCheckEntryPoint(r->entry, stage, entry.writeRef(), diag.writeRef());
    note();
    if (!entry) return fail("find the entry point");
    slang::IComponentType* parts[] = {m, entry};
    ComPtr<slang::IComponentType> all, linked;
    s->createCompositeComponentType(parts, 2, all.writeRef(), diag.writeRef());
    note();
    if (!all) return fail("compose the program");
    all->link(linked.writeRef(), diag.writeRef());
    note();
    if (!linked) return fail("link the program");
    ComPtr<slang::IBlob> code, json;
    linked->getEntryPointCode(0, 0, code.writeRef(), diag.writeRef());
    note();
    if (!code) return fail(r->metal ? "write Metal source" : "write SPIR-V");
    slang::ProgramLayout* layout = linked->getLayout(0, diag.writeRef());
    note();
    if (!layout || SLANG_FAILED(reflectionToJson((SlangReflection*)layout, nullptr, json.writeRef()))) return fail("describe the parameters");
    r->emit(r->user, r->metal ? METAL : SPIRV, code->getBufferPointer(), code->getBufferSize());
    r->emit(r->user, REFLECTION, json->getBufferPointer(), json->getBufferSize());
    return 1;
}

// An exception must not reach Rust: that would be undefined.
extern "C" int rendom_slang_compile(void* global, const Request* r) {
    const char* why = "finish the compile (an unknown C++ exception)";
    try {
        return compile(global, r);
    } catch (const std::bad_alloc&) {
        why = "finish the compile (no main memory left)";
    } catch (...) {
    }
    r->emit(r->user, FAILURE, why, strlen(why));
    return 0;
}
