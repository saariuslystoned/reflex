/*
 * sme2_gemm_packed.S — Single-smstart 32x32 (4-ZA tile) ARMv9 SME2 int8->int32 GEMM.
 *
 * Computes C[m_tiles*32, n_tiles*32] (row-major int32) from pre-packed panels:
 *   a_packed: [m_tiles][k_steps][2 * 64B]  (each 64B = 16 rows x 4 k-bytes)
 *   b_packed: [n_tiles][k_steps][2 * 64B]  (each 64B = 16 cols x 4 k-bytes)
 *
 * Strictly AAPCS64-safe, ZERO non-streaming NEON inside SM=1, ZERO LUTI4, SVL=64B.
 *
 * Signature:
 *   void sme2_gemm_i8i32_packed(
 *       const int8_t* a_packed,   // x0
 *       const int8_t* b_packed,   // x1
 *       int32_t* c_out,           // x2
 *       uint64_t m_tiles,         // x3  (m_rows / 32)
 *       uint64_t n_tiles,         // x4  (n_cols / 32)
 *       uint64_t k_steps,         // x5  (K / 4)
 *       uint64_t c_row_stride_b); // x6  (N * sizeof(int32_t))
 */

.arch armv9.2-a+sme+sme2
.text
.align 4

.global sme2_gemm_i8i32_packed
.type sme2_gemm_i8i32_packed, %function
sme2_gemm_i8i32_packed:
    /* Save callee-saved GPRs + FP regs OUTSIDE streaming mode */
    stp x19, x20, [sp, #-112]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp d8,  d9,  [sp, #64]
    stp d10, d11, [sp, #80]
    stp d12, d13, [sp, #96]
    stp d14, d15, [sp, #-16]!

    cbz x3, .Ldone_no_sme
    cbz x4, .Ldone_no_sme
    cbz x5, .Ldone_no_sme

    smstart
    ptrue p0.b
    ptrue p1.s

    /* x19 = a_panel_stride = k_steps * 128 */
    lsl x19, x5, #7
    /* x20 = b_panel_stride = k_steps * 128 */
    mov x20, x19
    /* x21 = 16 * c_row_stride_b (offset from top 16 rows to bottom 16 rows) */
    lsl x21, x6, #4
    /* x22 = 32 * c_row_stride_b (offset between m_tiles) */
    lsl x22, x6, #5

    mov x23, x0           /* a_m_base = a_packed */
    mov x24, x2           /* c_m_base = c_out */
    mov x25, x3           /* mt_rem = m_tiles */

.Lm_loop:
    mov x9,  x1           /* b_n_base = b_packed */
    mov x10, x24          /* c_mn_base = c_m_base */
    mov x26, x4           /* nt_rem = n_tiles */

.Ln_loop:
    zero {za}
    mov x11, x23          /* a_ptr = a_m_base */
    mov x12, x9           /* b_ptr = b_n_base */
    mov x13, x5           /* ks_rem = k_steps */

.Lk_loop:
    ld1b {z0.b}, p0/z, [x11]
    ld1b {z1.b}, p0/z, [x11, #1, mul vl]
    ld1b {z2.b}, p0/z, [x12]
    ld1b {z3.b}, p0/z, [x12, #1, mul vl]
    smopa za0.s, p0/m, p0/m, z0.b, z2.b
    smopa za1.s, p0/m, p0/m, z0.b, z3.b
    smopa za2.s, p0/m, p0/m, z1.b, z2.b
    smopa za3.s, p0/m, p0/m, z1.b, z3.b
    add x11, x11, #128
    add x12, x12, #128
    subs x13, x13, #1
    b.ne .Lk_loop

    /* Store 32x32 output tile into row-major C */
    mov x16, x10          /* c_top = c_mn_base */
    add x17, x10, x21     /* c_bot = c_mn_base + 16 * c_row_stride_b */
    mov w12, #0           /* r = 0..15 (must be w12..w15 for mova) */

.Lstore_loop:
    mova z0.s, p1/m, za0h.s[w12, 0]
    mova z1.s, p1/m, za1h.s[w12, 0]
    mova z2.s, p1/m, za2h.s[w12, 0]
    mova z3.s, p1/m, za3h.s[w12, 0]
    st1w {z0.s}, p1, [x16]
    st1w {z1.s}, p1, [x16, #1, mul vl]
    st1w {z2.s}, p1, [x17]
    st1w {z3.s}, p1, [x17, #1, mul vl]
    add x16, x16, x6
    add x17, x17, x6
    add w12, w12, #1
    cmp w12, #16
    b.lt .Lstore_loop

    add x9,  x9,  x20     /* b_n_base += b_panel_stride */
    add x10, x10, #128    /* c_mn_base += 32 * sizeof(int32_t) */
    subs x26, x26, #1
    b.ne .Ln_loop

    add x23, x23, x19     /* a_m_base += a_panel_stride */
    add x24, x24, x22     /* c_m_base += 32 * c_row_stride_b */
    subs x25, x25, #1
    b.ne .Lm_loop

    smstop

.Ldone_no_sme:
    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp, #96]
    ldp d10, d11, [sp, #80]
    ldp d8,  d9,  [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #112
    ret
.size sme2_gemm_i8i32_packed, .-sme2_gemm_i8i32_packed
