#include <utils.h>

void print_matrix(int m, int n, double* mat, int ndec) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            printf("%6.*f ", ndec, mat[i * n + j]);
        }
        printf("\n");
    }
}

void print_matrix_complex(int m, int n, lapack_complex_double* mat, int ndec) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double real = creal(mat[i * n + j]);
            double imag = cimag(mat[i * n + j]);
            printf("%6.*f + %6.*fi  ", ndec, real, ndec, imag);
        }
        printf("\n");
    }
}
