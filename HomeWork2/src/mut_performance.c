#define _GNU_SOURCE
#include <matmul.h>
#include <unistd.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    int opt, N;

    while((opt = getopt(argc, argv, "hm:")) != -1) {
        switch (opt) {
            case 'h':
                printf("Instruction: %s [-h] [-m N] [other...]\n", argv[0]);
                printf("  -h     Show this help information.\n");
                printf("  -m N   Test matrix multiplication. If N = 0 input is provided, the pre-designed calculation will be executed. Otherwise, test the performance of N-order square matrix multiplication.\n");
                return 0;
            case 'm':
                N = atoi(optarg);
                if (N == 0) {
                    test_matmul_accuracy();
                } else {
                    test_matmul_efficiency(N);
                }
                break;
        }
    }
    return 0;
}
