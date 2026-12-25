#define _GNU_SOURCE
#include "llama.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct llama_model * llama_model_load_from_file(const char * path_model, struct llama_model_params params) {
    typedef struct llama_model * (*fn_t)(const char *, struct llama_model_params);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "llama_model_load_from_file");
    static char ** pats = NULL;
    static size_t n_pats = 0;
    static int loaded = 0;
    static int devnull = 0;
    const char * env = getenv("FC11_PIN_PATTERNS");
    if (!loaded && env && *env) {
        loaded = 1;
        FILE * f = fopen(env, "r");
        if (f) {
            size_t cap = 1024; pats = malloc(cap * sizeof(char*));
            char line[1024];
            while (fgets(line, sizeof(line), f)) {
                size_t l = strlen(line);
                while (l && (line[l-1]=='\n' || line[l-1]=='\r')) line[--l]=0;
                if (!l) continue;
                if (n_pats == cap) { cap *= 2; pats = realloc(pats, cap * sizeof(char*)); }
                pats[n_pats++] = strdup(line);
            }
            fclose(f);
        }
        fprintf(stderr, "[pinpreload] loaded %zu patterns from %s\n", n_pats, env);
    }
    if (n_pats > 0) {
        void * cuda_buft = NULL;
        static int tried_buft = 0;
        if (!tried_buft) {
            tried_buft = 1;
            void * h = dlopen("libggml-cuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
            if (!h) h = dlopen("libggml-cuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
            if (h) cuda_buft = dlsym(h, "ggml_backend_cuda_host_buffer_type");
            if (!cuda_buft) cuda_buft = dlsym(RTLD_DEFAULT, "ggml_backend_cuda_host_buffer_type");
            if (cuda_buft) {
                ggml_backend_buffer_type_t (*f)(void) = (ggml_backend_buffer_type_t (*)(void))cuda_buft;
                ggml_backend_buffer_type_t bt = f();
                fprintf(stderr, "[pinpreload] cuda host buft = %p (%s)\n", (void*)bt, bt ? ggml_backend_buft_name(bt) : "null");
                cuda_buft = (void*)bt;
            } else fprintf(stderr, "[pinpreload] failed to resolve cuda host buft\n");
        } else {
            void * h = dlopen("libggml-cuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
            void * sym = h ? dlsym(h, "ggml_backend_cuda_host_buffer_type") : NULL;
            if (sym) { ggml_backend_buffer_type_t (*f)(void) = (ggml_backend_buffer_type_t (*)(void))sym; cuda_buft = (void*)f(); }
        }
        if (cuda_buft) {
            size_t n_old = 0;
            if (params.tensor_buft_overrides) {
                while (params.tensor_buft_overrides[n_old].pattern != NULL) n_old++;
            }
            struct llama_model_tensor_buft_override * arr = calloc(n_old + n_pats + 1, sizeof(*arr));
            for (size_t i=0;i<n_old;i++) arr[i]=params.tensor_buft_overrides[i];
            for (size_t i=0;i<n_pats;i++) {
                arr[n_old+i].pattern = pats[i];
                arr[n_old+i].buft = (ggml_backend_buffer_type_t)cuda_buft;
            }
            params.tensor_buft_overrides = arr;
            fprintf(stderr, "[pinpreload] overriding %zu existing + %zu pinned patterns\n", n_old, n_pats);
        }
    }
    return real_fn(path_model, params);
}
