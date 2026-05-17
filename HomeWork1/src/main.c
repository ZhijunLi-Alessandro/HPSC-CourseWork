#define _GNU_SOURCE
#include <matmul.h>
#include <realdiag.h>
#include <complexdiag.h>
#include <fftgauss.h>
#include <unistd.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    int opt, N;

    while((opt = getopt(argc, argv, "hm:r:c:f:")) != -1) {
        switch (opt) {
            case 'h':
                printf("Instruction: %s [-h] [-m N] [-r N] [-c N] [other...]\n", argv[0]);
                printf("  -h     Show this help information.\n");
                printf("  -m N   Test matrix multiplication. If N = 0 input is provided, the pre-designed calculation will be executed. Otherwise, test the performance of N-order square matrix multiplication.\n");
                printf("  -r N   Test Diagonalization of Real Symmetric Matrices. If N = 0 input is provided, the pre-designed diagonalization will be executed. Otherwise, test the performance of diagonalization of N-order real symmetric matrices.\n");
                printf("  -c N   Test Diagonalization of Complex Symmetric Matrices. If N = 0 input is provided, the pre-designed diagonalization will be executed. Otherwise, test the performance of diagonalization of N-order complex symmetric matrices.\n");
                return 0;
            case 'm':
                N = atoi(optarg);
                if (N == 0) {
                    test_matmul_accuracy();
                } else {
                    test_matmul_efficiency(N);
                }
                break;
            case 'r':
                N = atoi(optarg);
                if (N == 0) {
                    test_realdiag_accuracy();
                } else {
                    test_realdiag_efficiency(N);
                }
                break;
            case 'c':
                N = atoi(optarg);
                if (N == 0) {
                    test_complexdiag_accuracy();
                } else {
                    test_complexdiag_efficiency(N);
                }
                break;
            case 'f':
                N = atoi(optarg);
                if (N == 0) {
                    test_fftgauss_accuracy();
                } else {
                    test_fftgauss_efficiency(N);
                }
                break;
        }
    }
    return 0;
}
