// gcc -O2 -o dram_map_json dram_map_json.c
// ./dram_map_json
// Copy output to mem.json
#include <stdint.h>
#include <stdio.h>

// Sudoku Outputs (from results/memory/sudoku.txt)
static const uint64_t FUNCTIONS[] = {
    0x4080ULL, 0x48000ULL, 0x90000ULL, 0x120000ULL, 0x1b300ULL,
};
static const uint64_t ROW_BITS    = 0x3fffc0000ULL;
static const uint64_t COLUMN_BITS = 0x1fc0ULL;

#define NFUNCS ((int)(sizeof FUNCTIONS / sizeof FUNCTIONS[0]))

static int popcount_u64(uint64_t x) { int n = 0; for (; x; x &= x - 1) n++; return n; }

/* print a mask as a JSON array of its set bit positions, LSB first */
static void print_bit_list(uint64_t mask) {
    putchar('[');
    for (int b = 0, first = 1; b < 64; b++)
        if ((mask >> b) & 1) { printf(first ? "%d" : ", %d", b); first = 0; }
    putchar(']');
}

int main(void) {
    uint64_t bank_union = 0;
    for (int i = 0; i < NFUNCS; i++) bank_union |= FUNCTIONS[i];

    uint64_t row_keep = ROW_BITS & ~bank_union;   /* = ROW_KEEP_MASK */
    uint64_t column   = COLUMN_BITS;

    if (ROW_BITS & bank_union)
        fprintf(stderr, "note: removed %d bank bit(s) from the row mask (0x%llx -> 0x%llx)\n",
                popcount_u64(ROW_BITS & bank_union),
                (unsigned long long)ROW_BITS, (unsigned long long)row_keep);

    uint64_t clash = row_keep & column;
    if (clash) {
        fprintf(stderr, "WARNING: row and column share bit(s):");
        for (int b = 0; b < 64; b++) if ((clash >> b) & 1) fprintf(stderr, " %d", b);
        fprintf(stderr, "\n  A bit must belong to exactly one of row/column; decide which "
                        "owns these before hammering.\n");
    }

    printf("\"dram_map\": {\n");
    printf("  \"channel\": [],\n");
    printf("  \"rank\": [],\n");
    printf("  \"bankgroup\": [],\n");
    printf("  \"bank\": [\n");
    for (int i = 0; i < NFUNCS; i++) {
        printf("    ");
        print_bit_list(FUNCTIONS[i]);
        printf(i + 1 < NFUNCS ? ",\n" : "\n");
    }
    printf("  ],\n");
    printf("  \"row\": ");    print_bit_list(row_keep); printf(",\n");
    printf("  \"column\": "); print_bit_list(column);   printf("\n");
    printf("}\n");
    return 0;
}