#ifndef REALDIAG_H
#define REALDIAG_H
#endif

// #define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <lapacke.h>
#include <utils.h>

void test_realdiag_accuracy();

void test_realdiag_efficiency(int N);
