#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libdeflate.h"

static unsigned char *slurp(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        exit(2);
    }
    size_t capacity = 1 << 20, length = 0;
    unsigned char *bytes = malloc(capacity);
    for (;;) {
        if (length == capacity) {
            capacity *= 2;
            bytes = realloc(bytes, capacity);
        }
        size_t got = fread(bytes + length, 1, capacity - length, file);
        if (got == 0) {
            break;
        }
        length += got;
    }
    fclose(file);
    *size = length;
    return bytes;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: libdeflate-check COMPRESSED ORIGINAL\n"
                        "Decodes every gzip member with libdeflate and exits 0 only if the result is ORIGINAL.\n");
        return 2;
    }
    size_t compressed_size, original_size;
    unsigned char *compressed = slurp(argv[1], &compressed_size);
    unsigned char *original = slurp(argv[2], &original_size);
    unsigned char *output = malloc(original_size + 1);
    struct libdeflate_decompressor *decompressor = libdeflate_alloc_decompressor();
    size_t consumed = 0, produced = 0, members = 0;
    do {
        size_t in_used = 0, out_made = 0;
        enum libdeflate_result result = libdeflate_gzip_decompress_ex(
            decompressor, compressed + consumed, compressed_size - consumed,
            output + produced, original_size + 1 - produced, &in_used, &out_made);
        if (result != LIBDEFLATE_SUCCESS) {
            printf("member %zu at byte %zu: libdeflate result %d\n", members, consumed, (int)result);
            return 1;
        }
        consumed += in_used;
        produced += out_made;
        members++;
    } while (consumed < compressed_size);
    if (produced != original_size || memcmp(output, original, original_size) != 0) {
        printf("decoded %zu bytes from %zu members; they differ from the %zu-byte original\n", produced, members, original_size);
        return 1;
    }
    return 0;
}
