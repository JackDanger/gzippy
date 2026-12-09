#ifndef MINIZ_EXPORT_H
#define MINIZ_EXPORT_H
/* static build: default visibility — the equivalent of CMake's
   GenerateExportHeader(miniz) with a static library (see build.rs, which
   regenerates the same header into OUT_DIR for the cargo-cc path). */
#ifndef MINIZ_EXPORT
#define MINIZ_EXPORT
#endif
#endif
