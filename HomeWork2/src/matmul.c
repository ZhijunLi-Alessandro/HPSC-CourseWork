#include <matmul.h>

void ijk_matmul(double* A, double *B, double *C, int m, int n, int p) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0;
            for (int k = 0; k < p; k++) {
                sum += A[i*p + k] * B[k*n + j];
            }
            C[i*n + j] = sum;
        }
    }
    return;
}

void ikj_matmul(double* A, double *B, double *C, int m, int n, int p) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            C[i*n + j] = 0;
        }
        for (int k = 0; k < p; k++) {
            double a_ik = A[i*p + k];
            for (int j = 0; j < n; j++) {
                C[i*n + j] += a_ik * B[k*n + j];
            }
        }
    }
    return;
}

void test_matmul_accuracy() {
    int m=3, n=4, p=2;

    double a[3][2] = {{1, 2}, {3, 4}, {5, 6}};
    double b[2][4] = {{7, 8, 9, 10}, {11, 12, 13, 14}};
    double c1[3][4] = {0};
    double c2[3][4] = {0};
    double c3[3][4] = {0};

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, p, 1.0, (double*)a, 2, (double*)b, 4, 0.0, (double*)c1, 4);
    ijk_matmul((double*)a, (double*)b, (double*)c2, m, n, p);
    ikj_matmul((double*)a, (double*)b, (double*)c3, m, n, p);

    printf("Matrix A:\n");
    print_matrix(m, p, (double*)a, 1);
    printf("Matrix B:\n");
    print_matrix(p, n, (double*)b, 1);
    printf("Matrix C = A * B (CBLAS):\n");
    print_matrix(m, n, (double*)c1, 1);
    printf("Matrix C = A * B (i-j-k loop):\n");
    print_matrix(m, n, (double*)c2, 1);
    printf("Matrix C = A * B (i-k-j loop):\n");
    print_matrix(m, n, (double*)c3, 1);

    return;
}

void test_matmul_efficiency(int N) {
    clock_t blas_start, blas_end, ijk_start, ijk_end, ikj_start, ikj_end;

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
    double *C3 = (double*)aligned_alloc(alignment, size);
    if (A == NULL || B == NULL || C1 == NULL || C2 == NULL || C3 ==NULL) {
        fprintf(stderr, "Error: Memory allocation failed!\n");
        exit(1);
    }

    srand(time(NULL));
    for (int i = 0; i < N * N; i++) {
        A[i] = (double)rand() / RAND_MAX;
        B[i] = (double)rand() / RAND_MAX;
        C1[i] = 0.0;
        C2[i] = 0.0;
        C3[i] = 0.0;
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

    ijk_start = clock();
    for (int iter = 0; iter < 10; iter++) {
        ijk_matmul(A, B, C2, N, N, N);
    }
    ijk_end = clock();

    double ijk_time = ((double) (ijk_end - ijk_start)) / CLOCKS_PER_SEC / 10.0;
    double ijk_GFLOPS = 2.0 * N * N * N / ijk_time / 1e9;
    printf("Average i-j-k Time: %.8f\n", ijk_time);
    printf("Average i-j-k GFLOPS: %.3f\n", ijk_GFLOPS);
    
    ikj_start = clock();
    for (int iter = 0; iter < 10; iter++) {
        ikj_matmul(A, B, C3, N, N, N);
    }
    ikj_end = clock();

    double ikj_time = ((double) (ikj_end - ikj_start)) / CLOCKS_PER_SEC / 10.0;
    double ikj_GFLOPS = 2.0 * N * N * N / ikj_time / 1e9;
    printf("Average i-k-j Time: %.8f\n", ikj_time);
    printf("Average i-k-j GFLOPS: %.3f\n", ikj_GFLOPS);

    free(A);
    free(B);
    free(C1);
    free(C2);
    free(C3);
    
    return;
}