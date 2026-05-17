#ifndef UTILS_H
#define UTILS_H
#endif

#include <stdio.h>
#include <lapacke.h>
#include <complex.h>

void print_matrix(int m, int n, double* mat, int ndec);

void print_matrix_complex(int m, int n, lapack_complex_double* mat, int ndec);
