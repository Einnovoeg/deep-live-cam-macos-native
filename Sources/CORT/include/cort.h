#pragma once

#include <stddef.h>
#include <stdint.h>

/// Last error message (thread-local is overkill here; sessions are
/// created/used under the caller's lock).
const char* cort_error(void);

/// Create the shared ORT environment. Idempotent. Returns 0 on success.
int cort_init(void);

/// Create an inference session for `path`.
/// `use_coreml != 0` appends the CoreML EP with the same options the Python
/// app uses (MLProgram, MLComputeUnits ALL). Returns NULL on failure.
void* cort_create_session(const char* path, int use_coreml);

/// Run a session with 1-2 float inputs and a single float output.
/// Shapes are int64 arrays of length n0/n1. `out` must hold `out_count`
/// floats; fails if the model produces more. Returns 0 on success.
int cort_run(void* session,
             const char* in0, const float* d0, const int64_t* s0, int n0,
             const char* in1, const float* d1, const int64_t* s1, int n1,
             const char* out0, float* out, int64_t out_count);

/// Run a session with one float input and several float outputs (e.g. the
/// 9-head RetinaFace detector). `out_csv` is a comma-separated output-name
/// list; each output is copied into `flat` at running offsets with capacity
/// `caps[i]`, actual counts written back to `counts[i]`. Fails if any output
/// is larger than its capacity. Returns 0 on success.
int cort_run_multi_flat(void* session,
                        const char* in0, const float* d0, const int64_t* s0, int n0,
                        const char* out_csv, float* flat,
                        const int64_t* caps, int64_t* counts, int n_out);

/// Write the session's tensor IO as a JSON object into `buf` (NUL-terminated),
/// e.g. {"inputs":[{"name":"target","shape":[1,3,128,128]}],"outputs":[...]}.
/// Returns 0 on success; -1 when the buffer is too small or ORT fails (see
/// `cort_error()`). Used to adapt to different model signatures instead of
/// hard-coding input/output names.
int cort_io_info(void* session, char* buf, int buflen);

void cort_free_session(void* session);
