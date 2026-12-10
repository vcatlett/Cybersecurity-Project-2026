#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <x86intrin.h>

#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#define MAP_HUGE_1G (MAP_HUGETLB | (30 << 26))

// Allocate a zeroed 1 GiB hugepage
void *hk_mmap_1gib(uint64_t size)
{
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGE_1G, -1, 0);
    if (p == MAP_FAILED)
        return 0;
    memset(p, 0, size);
    return p;
}

// One row-conflict-timed access of a,b in cycles (reads both, times, flushes).
uint64_t hk_taccess(char *a, char *b)
{
    _mm_mfence();
    uint64_t t0 = __rdtsc();
    _mm_lfence();
    (void)*(volatile char *)a;
    (void)*(volatile char *)b;
    _mm_lfence();
    uint64_t t1 = __rdtsc();
    _mm_clflush(a);
    _mm_clflush(b);
    _mm_mfence();
    return t1 - t0;
}
static int cmp_u64(const void *x, const void *y)
{
    uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}
// Median of trials timed accesses
uint64_t hk_med_access(char *a, char *b, int trials)
{
    uint64_t s[64];
    if (trials > 64)
        trials = 64;
    if (trials < 1)
        trials = 1;
    for (int i = 0; i < trials; i++)
        s[i] = hk_taccess(a, b);
    for (int i = 1; i < trials; i++)
    {
        uint64_t v = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] > v)
        {
            s[j + 1] = s[j];
            j--;
        }
        s[j + 1] = v;
    }
    (void)cmp_u64;
    return s[trials / 2];
}

// Blacksmith-style hammer
void hk_hammer_seq(char **addr, int *seq, int seqlen, uint64_t iters, int use_opt)
{
    uint64_t done = 0;
    if (use_opt)
    {
        while (done < iters)
        {
            for (int s = 0; s < seqlen; s++)
            {
                char *a = addr[seq[s]];
                (void)*(volatile char *)a;
                asm volatile("clflushopt (%0)" ::"r"(a) : "memory");
            }
            _mm_sfence();
            done += seqlen;
        }
    }
    else
    {
        while (done < iters)
        {
            for (int s = 0; s < seqlen; s++)
            {
                char *a = addr[seq[s]];
                (void)*(volatile char *)a;
                _mm_clflush(a);
            }
            done += seqlen;
        }
    }
}

// Flush to make sure we aren't reading from cache
void hk_flush_range(char *p, uint64_t len)
{
    for (uint64_t o = 0; o < len; o += 64)
        _mm_clflush(p + o);
    _mm_mfence();
}

// Flush a list of cache lines
void hk_flush_lines(char **addr, int n)
{
    for (int i = 0; i < n; i++)
        _mm_clflush(addr[i]);
    _mm_mfence();
}