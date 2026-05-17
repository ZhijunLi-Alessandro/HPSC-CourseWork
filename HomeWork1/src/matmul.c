#include <matmul.h>

// void fill_random_matrix(int m, int n, double* mat) {
//     for (int i = 0; i < m * n; i++) {
//         mat[i] = (double)rand() / (double)RAND_MAX;
//     }
// }

void test_matmul_accuracy() {
    int m=3, n=4, k=2;

    double a[3][2] = {{1, 2}, {3, 4}, {5, 6}};
    double b[2][4] = {{7, 8, 9, 10}, {11, 12, 13, 14}};
    double c[3][4] = {0};

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, (double*)a, 2, (double*)b, 4, 0.0, (double*)c, 4);

    printf("Matrix A:\n");
    print_matrix(m, k, (double*)a, 1);
    printf("Matrix B:\n");
    print_matrix(k, n, (double*)b, 1);
    printf("Matrix C = A * B:\n");
    print_matrix(m, n, (double*)c, 1);

    return;
}

void test_matmul_efficiency(int N) {
    clock_t blas_start, blas_end, naive_start, naive_end;

    // double *A, *B, *C1, *C2;
    // posix_memalign((void**)&A, 64, N * N * sizeof(double));
    // posix_memalign((void**)&B, 64, N * N * sizeof(double));
    // posix_memalign((void**)&C1, 64, N * N * sizeof(double));
    // posix_memalign((void**)&C2, 64, N * N * sizeof(double));

    size_t size = N * N * sizeof(double);
    size_t alignment = 64;
    double *A = (double*)aligned_alloc(alignment, size);
    double *B = (double*)aligned_alloc(alignment, size);
    double *C1 = (double*)aligned_alloc(alignment, size);
    double *C2 = (double*)aligned_alloc(alignment, size);
    if (A == NULL || B == NULL || C1 == NULL || C2 == NULL) {
        fprintf(stderr, "Error: Memory allocation failed!\n");
        exit(1);
    }

    srand(time(NULL));
    for (int i = 0; i < N * N; i++) {
        A[i] = (double)rand() / RAND_MAX;
        B[i] = (double)rand() / RAND_MAX;
        C1[i] = 0.0;
        C2[i] = 0.0;
    }
    
    blas_start = clock();
    for (int iter = 0; iter < 10; iter++) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, (double*)A, N, (double*)B, N, 0.0, (double*)C1, N);
    }
    blas_end = clock();

    double blas_time = ((double) (blas_end - blas_start)) / CLOCKS_PER_SEC / 10.0;
    double blas_GFLOPS = 2.0 * N * N * N / blas_time / 1e9;
    printf("Average BLAS Time: %.8f\n", blas_time);
    printf("Average BLAS GFLOPS: %.3f\n", blas_GFLOPS);

    naive_start = clock();
    for (int iter = 0; iter < 10; iter++) {
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                double sum = 0;
                for (int k = 0; k < N; k++) {
                    sum += A[i*N + k] * B[k*N + j];
                }
                C2[i*N + j] = sum;
            }
        }
    }
    naive_end = clock();

    double naive_time = ((double) (naive_end - naive_start)) / CLOCKS_PER_SEC / 10.0;
    double naive_GFLOPS = 2.0 * N * N * N / naive_time / 1e9;
    printf("Average Naive Time: %.8f\n", naive_time);
    printf("Average Naive GFLOPS: %.3f\n", naive_GFLOPS);

    free(A);
    free(B);
    free(C1);
    free(C2);

    return;
}