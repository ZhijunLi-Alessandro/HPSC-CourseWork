#ifndef FFTGAUSS_H
#define FFTGAUSS_H
#endif

// #define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <fftw3.h>
#include <math.h>
#include <utils.h>

void test_fftgauss_accuracy();

void test_fftgauss_efficiency(int N);
