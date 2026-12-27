#include "cort.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime_c_api.h"
#include "coreml_provider_factory.h"

static const OrtApi* g_api = NULL;
static OrtEnv* g_env = NULL;
static char g_err[1024];

const char* cort_error(void) {
    return g_err;
}

static void set_err(const char* msg) {
    strncpy(g_err, msg, sizeof(g_err) - 1);
    g_err[sizeof(g_err) - 1] = '\0';
}

static int fail(OrtStatus* s) {
    if (s != NULL) {
        const char* msg = g_api->GetErrorMessage(s);
        set_err(msg != NULL ? msg : "unknown onnxruntime error");
        g_api->ReleaseStatus(s);
        return -1;
    }
    return 0;
}

int cort_init(void) {
    if (g_api != NULL) {
        return 0;
    }
    g_err[0] = '\0';
    const OrtApiBase* base = OrtGetApiBase();
    if (base == NULL) {
        set_err("OrtGetApiBase returned NULL");
        return -1;
    }
    g_api = base->GetApi(ORT_API_VERSION);
    if (g_api == NULL) {
        set_err("GetApi(ORT_API_VERSION) returned NULL");
        return -1;
    }
    if (fail(g_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "dlc", &g_env))) {
        return -1;
    }
    return 0;
}

void* cort_create_session(const char* path, int use_coreml) {
    if (cort_init() != 0) {
        return NULL;
    }
    OrtSessionOptions* opts = NULL;
    if (fail(g_api->CreateSessionOptions(&opts))) {
        return NULL;
    }
    g_api->SetIntraOpNumThreads(opts, 4);
    if (use_coreml) {
        // Same provider options as modules/processors/frame/_onnx_enhancer.py.
        const char* keys[] = {"ModelFormat", "MLComputeUnits",
                              "AllowLowPrecisionAccumulationOnGPU", "EnableOnSubgraphs"};
        const char* values[] = {"MLProgram", "ALL", "1", "1"};
        OrtStatus* s = g_api->SessionOptionsAppendExecutionProvider(
            opts, "CoreMLExecutionProvider", keys, values, 4);
        if (fail(s)) {
            g_api->ReleaseSessionOptions(opts);
            return NULL;
        }
    }
    OrtSession* session = NULL;
    OrtStatus* s = g_api->CreateSession(g_env, path, opts, &session);
    g_api->ReleaseSessionOptions(opts);
    if (fail(s)) {
        return NULL;
    }
    return (void*)session;
}

static int64_t elem_count(const int64_t* shape, int n) {
    int64_t c = 1;
    for (int i = 0; i < n; i++) {
        c *= shape[i];
    }
    return c;
}

int cort_run(void* session,
             const char* in0, const float* d0, const int64_t* s0, int n0,
             const char* in1, const float* d1, const int64_t* s1, int n1,
             const char* out0, float* out, int64_t out_count) {
    if (session == NULL || in0 == NULL || d0 == NULL || out == NULL || out0 == NULL) {
        set_err("cort_run: null argument");
        return -1;
    }
    OrtMemoryInfo* mem = NULL;
    if (fail(g_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem))) {
        return -1;
    }
    OrtValue* t0 = NULL;
    if (fail(g_api->CreateTensorWithDataAsOrtValue(
            mem, (void*)d0, (size_t)elem_count(s0, n0) * sizeof(float),
            s0, (size_t)n0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t0))) {
        g_api->ReleaseMemoryInfo(mem);
        return -1;
    }
    OrtValue* t1 = NULL;
    const char* in_names[2] = {in0, in1};
    OrtValue* in_vals[2] = {t0, NULL};
    size_t nin = 1;
    if (in1 != NULL && d1 != NULL) {
        if (fail(g_api->CreateTensorWithDataAsOrtValue(
                mem, (void*)d1, (size_t)elem_count(s1, n1) * sizeof(float),
                s1, (size_t)n1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t1))) {
            g_api->ReleaseValue(t0);
            g_api->ReleaseMemoryInfo(mem);
            return -1;
        }
        in_vals[1] = t1;
        nin = 2;
    }
    const char* out_names[1] = {out0};
    OrtValue* out_val = NULL;
    OrtStatus* s = g_api->Run((OrtSession*)session, NULL, in_names, in_vals, nin,
                              out_names, 1, &out_val);
    g_api->ReleaseValue(t0);
    if (t1 != NULL) {
        g_api->ReleaseValue(t1);
    }
    g_api->ReleaseMemoryInfo(mem);
    if (fail(s)) {
        return -1;
    }
    OrtTensorTypeAndShapeInfo* info = NULL;
    if (fail(g_api->GetTensorTypeAndShape(out_val, &info))) {
        g_api->ReleaseValue(out_val);
        return -1;
    }
    size_t produced = 0;
    if (fail(g_api->GetTensorShapeElementCount(info, &produced))) {
        g_api->ReleaseTensorTypeAndShapeInfo(info);
        g_api->ReleaseValue(out_val);
        return -1;
    }
    g_api->ReleaseTensorTypeAndShapeInfo(info);
    if ((int64_t)produced > out_count) {
        set_err("cort_run: output larger than buffer");
        g_api->ReleaseValue(out_val);
        return -1;
    }
    float* data = NULL;
    if (fail(g_api->GetTensorMutableData(out_val, (void**)&data))) {
        g_api->ReleaseValue(out_val);
        return -1;
    }
    memcpy(out, data, produced * sizeof(float));
    g_api->ReleaseValue(out_val);
    return 0;
}

int cort_run_multi_flat(void* session,
                        const char* in0, const float* d0, const int64_t* s0, int n0,
                        const char* out_csv, float* flat,
                        const int64_t* caps, int64_t* counts, int n_out) {
    if (session == NULL || in0 == NULL || d0 == NULL || out_csv == NULL ||
        flat == NULL || caps == NULL || counts == NULL || n_out <= 0 || n_out > 16) {
        set_err("cort_run_multi_flat: null argument");
        return -1;
    }
    char* csv = strdup(out_csv);
    if (csv == NULL) {
        set_err("cort_run_multi_flat: out of memory");
        return -1;
    }
    const char* names[16];
    int found = 0;
    for (char* tok = strtok(csv, ","); tok != NULL && found < n_out;
         tok = strtok(NULL, ",")) {
        names[found++] = tok;
    }
    if (found != n_out) {
        set_err("cort_run_multi_flat: name count mismatch");
        free(csv);
        return -1;
    }
    OrtMemoryInfo* mem = NULL;
    if (fail(g_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem))) {
        free(csv);
        return -1;
    }
    OrtValue* t0 = NULL;
    if (fail(g_api->CreateTensorWithDataAsOrtValue(
            mem, (void*)d0, (size_t)elem_count(s0, n0) * sizeof(float),
            s0, (size_t)n0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t0))) {
        g_api->ReleaseMemoryInfo(mem);
        free(csv);
        return -1;
    }
    OrtValue* outs[16] = {0};
    OrtStatus* s = g_api->Run((OrtSession*)session, NULL, &in0, &t0, 1,
                              names, (size_t)n_out, outs);
    g_api->ReleaseValue(t0);
    g_api->ReleaseMemoryInfo(mem);
    free(csv);
    if (fail(s)) {
        return -1;
    }
    int rc = 0;
    int64_t offset = 0;
    for (int i = 0; i < n_out; i++) {
        OrtTensorTypeAndShapeInfo* info = NULL;
        size_t produced = 0;
        float* data = NULL;
        if (fail(g_api->GetTensorTypeAndShape(outs[i], &info)) ||
            fail(g_api->GetTensorShapeElementCount(info, &produced))) {
            if (info != NULL) {
                g_api->ReleaseTensorTypeAndShapeInfo(info);
            }
            g_api->ReleaseValue(outs[i]);
            rc = -1;
            break;
        }
        g_api->ReleaseTensorTypeAndShapeInfo(info);
        if ((int64_t)produced > caps[i]) {
            set_err("cort_run_multi_flat: output larger than buffer");
            g_api->ReleaseValue(outs[i]);
            rc = -1;
            break;
        }
        if (fail(g_api->GetTensorMutableData(outs[i], (void**)&data))) {
            g_api->ReleaseValue(outs[i]);
            rc = -1;
            break;
        }
        memcpy(flat + offset, data, produced * sizeof(float));
        counts[i] = (int64_t)produced;
        offset += (int64_t)produced;
        g_api->ReleaseValue(outs[i]);
    }
    return rc;
}

static int json_append(char* buf, int buflen, int* pos, const char* s) {
    int len = (int)strlen(s);
    if (*pos + len + 1 > buflen) {
        set_err("cort_io_info: buffer too small");
        return -1;
    }
    memcpy(buf + *pos, s, (size_t)len);
    *pos += len;
    buf[*pos] = '\0';
    return 0;
}

static int json_append_int(char* buf, int buflen, int* pos, int64_t v) {
    char tmp[32];
    snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    return json_append(buf, buflen, pos, tmp);
}

/// Append one {"name":...,"shape":[...]} object.
static int append_tensor(char* buf, int buflen, int* pos, const char* name,
                         const int64_t* dims, int n_dims) {
    if (json_append(buf, buflen, pos, "{\"name\":\"") != 0) return -1;
    if (json_append(buf, buflen, pos, name) != 0) return -1;
    if (json_append(buf, buflen, pos, "\",\"shape\":[") != 0) return -1;
    for (int i = 0; i < n_dims; i++) {
        if (i > 0 && json_append(buf, buflen, pos, ",") != 0) return -1;
        if (json_append_int(buf, buflen, pos, dims[i]) != 0) return -1;
    }
    return json_append(buf, buflen, pos, "]}");
}

static int append_io_section(char* buf, int buflen, int* pos, OrtSession* session,
                             int is_input) {
    size_t count = 0;
    OrtAllocator* allocator = NULL;
    if (fail(g_api->GetAllocatorWithDefaultOptions(&allocator))) {
        return -1;
    }
    if (is_input) {
        if (fail(g_api->SessionGetInputCount(session, &count))) return -1;
    } else {
        if (fail(g_api->SessionGetOutputCount(session, &count))) return -1;
    }
    if (json_append(buf, buflen, pos, is_input ? "\"inputs\":[" : "\"outputs\":[") != 0) {
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        char* name = NULL;
        OrtTypeInfo* typeinfo = NULL;
        if (is_input) {
            if (fail(g_api->SessionGetInputName(session, i, allocator, &name))) return -1;
            if (fail(g_api->SessionGetInputTypeInfo(session, i, &typeinfo))) return -1;
        } else {
            if (fail(g_api->SessionGetOutputName(session, i, allocator, &name))) return -1;
            if (fail(g_api->SessionGetOutputTypeInfo(session, i, &typeinfo))) return -1;
        }
        int64_t dims[8];
        int n_dims = 0;
        const OrtTensorTypeAndShapeInfo* tensor = NULL;
        if (fail(g_api->CastTypeInfoToTensorInfo(typeinfo, &tensor)) || tensor == NULL) {
            g_api->ReleaseTypeInfo(typeinfo);
            if (name != NULL) allocator->Free(allocator, name);
            return -1;
        }
        size_t dc = 0;
        if (fail(g_api->GetDimensionsCount(tensor, &dc)) || dc > 8) {
            g_api->ReleaseTypeInfo(typeinfo);
            if (name != NULL) allocator->Free(allocator, name);
            return -1;
        }
        if (fail(g_api->GetDimensions(tensor, dims, dc))) {
            g_api->ReleaseTypeInfo(typeinfo);
            if (name != NULL) allocator->Free(allocator, name);
            return -1;
        }
        n_dims = (int)dc;
        g_api->ReleaseTypeInfo(typeinfo);
        if (i > 0 && json_append(buf, buflen, pos, ",") != 0) {
            if (name != NULL) allocator->Free(allocator, name);
            return -1;
        }
        int rc = append_tensor(buf, buflen, pos, name != NULL ? name : "", dims, n_dims);
        if (name != NULL) {
            allocator->Free(allocator, name);
        }
        if (rc != 0) return -1;
    }
    return json_append(buf, buflen, pos, "]");
}

int cort_io_info(void* session, char* buf, int buflen) {
    if (session == NULL || buf == NULL || buflen < 16) {
        set_err("cort_io_info: null argument");
        return -1;
    }
    buf[0] = '\0';
    int pos = 0;
    if (json_append(buf, buflen, &pos, "{") != 0) return -1;
    if (append_io_section(buf, buflen, &pos, (OrtSession*)session, 1) != 0) return -1;
    if (json_append(buf, buflen, &pos, ",") != 0) return -1;
    if (append_io_section(buf, buflen, &pos, (OrtSession*)session, 0) != 0) return -1;
    return json_append(buf, buflen, &pos, "}");
}

void cort_free_session(void* session) {
    if (session != NULL && g_api != NULL) {
        g_api->ReleaseSession((OrtSession*)session);
    }
}
