#ifndef MATMUL_H
#define MATMUL_H
#endif

// #define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cblas.h>
#include <utils.h>

void test_matmul_accuracy();

void test_matmul_efficiency(int N);
