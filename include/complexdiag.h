#ifndef COMPLEXDIAG_H
#define COMPLEXDIAG_H
#endif

// #define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <lapacke.h>
#include <complex.h>
#include <utils.h>

void test_complexdiag_accuracy();

void test_complexdiag_efficiency(int N);
