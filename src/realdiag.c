#include <realdiag.h>

void test_realdiag_accuracy() {
    int n=4;
    double a[4][4] = {{3, 1, 0, 2},
                      {1, 3, 2, 0},
                      {0, 2, 3, 1},
                      {2, 0, 1, 3}};
    double w[4] = {0};
    printf("Matrix to be diagonalized:\n");
    print_matrix(n, n, (double*)a, 1);

    int info = LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', n, (double*)a, n, w);
    if (info != 0) {
        printf("Failed to diagonalize matrix.\n");
        exit(info);
    } else {
        printf("Eigenvalue:\n");
        print_matrix(1, n, w, 1);
        printf("Eigenvector:\n");
        print_matrix(n, n, (double*)a, 1);
    }
    return;
}

void test_realdiag_efficiency(int N) {
    clock_t lapack_QR_start, lapack_QR_end, lapack_DC_start, lapack_DC_end;
    size_t size = N * N * sizeof(double);
    size_t alignment = 64;
    int info1, info2;
    double *A1 = (double*)aligned_alloc(alignment, size);
    double *A2 = (double*)aligned_alloc(alignment, size);
    double *w1 = (double*)aligned_alloc(alignment, N * sizeof(double));
    double *w2 = (double*)aligned_alloc(alignment, N * sizeof(double));
    if (A1 == NULL || A2 == NULL || w1 == NULL || w2 == NULL) {
        fprintf(stderr, "Error: Memory allocation failed!\n");
        exit(1);
    }

    srand(time(NULL));
    for (int i = 0; i < N; i++) {
        for (int j = i; j < N; j++) {
            double val = (double)rand() / RAND_MAX * 2.0 - 1.0;
            A1[i * N + j] = val;
            A2[i * N + j] = val;
            if (i != j) {
                A1[j * N + i] = val;
                A2[j * N + i] = val;
            }
        }
        w1[i] = 0;
        w2[i] = 0;
    }

    lapack_QR_start = clock();
    for (int iter = 0; iter < 10; iter++) {
        info1 = LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', N, A1, N, w1);
    }
    lapack_QR_end = clock();
    if (info1 != 0) {
        printf("Failed to diagonalize matrix using QR decomposition.\n");
    }
    double QR_time = ((double) (lapack_QR_end - lapack_QR_start)) / CLOCKS_PER_SEC / 10.0;
    // double QR_GFLOPS = 2.0 * N * N * N / QR_time / 1e9;
    printf("Average Lapack QR decomposition Time: %.8f\n", QR_time);
    // printf("Lapack QR decomposition GFLOPS: %.1f\n", QR_GFLOPS);

    lapack_DC_start = clock();
    for (int iter = 0; iter < 10; iter++) {
        info2 = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'U', N, A2, N, w2);
    }
    lapack_DC_end = clock();
    if (info2 != 0) {
        printf("Failed to diagonalize matrix using Divide & Conquer.\n");
    }
    double DC_time = ((double) (lapack_DC_end - lapack_DC_start)) / CLOCKS_PER_SEC / 10.0;
    // double DC_GFLOPS = 2.0 * N * N * N / DC_time / 1e9;
    printf("Average Lapack Divide & Conquer Time: %.8f\n", DC_time);
    // printf("Lapack Divide & Conquer GFLOPS: %.1f\n", DC_GFLOPS);

    free(A1);
    free(A2);
    free(w1);
    free(w2);

    return;
}