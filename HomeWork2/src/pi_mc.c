#include <stdio.h>
#include <errno.h>
#include <time.h>
#include <stdlib.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

int main(int argc, char* argv[]) {
    #ifdef USE_MPI
        MPI_Init(&argc, &argv);
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    #else
        int rank = 0;
        int size = 1;
    #endif
    
    long long n_total = 0, count = 0;
    double start_time, end_time;

    if (rank == 0) {
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <number>\n", argv[0]);
            n_total = -1;
        } else {
            char *endptr = NULL;
            errno = 0;
            n_total = strtoll(argv[1], &endptr, 10);
            if (errno == ERANGE) {
                fprintf(stderr, "Error: Value out of range for long long\n");
                n_total = -1;
            } else {
                if (endptr == argv[1] || *endptr != '\0') {
                    fprintf(stderr, "Error: Invalid number format: '%s'\n", argv[1]);
                    n_total = -1;
                }
            }
        }
    }

    #ifdef USE_MPI
        MPI_Bcast(&n_total, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
        if (n_total < 0) {
            MPI_Finalize();
            return 1;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        start_time = MPI_Wtime();
    #else
        if (n_total < 0) return 1;
        start_time = (double) clock() / CLOCKS_PER_SEC;
    #endif

    long long n_local = n_total / size;
    int residue = n_total % size;
    if (rank < residue) n_local++;

    srand(time(NULL) + rank);

    for (long long i = 0; i < n_local; i++) {
        double x = (double) rand() / RAND_MAX;
        double y = (double) rand() / RAND_MAX;
        if (x*x + y*y <= 1.0) count++;
    }

    #ifdef USE_MPI
        long long global_count;
        MPI_Reduce(&count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        end_time = MPI_Wtime();
    #else
        long long global_count = count;
        end_time = (double) clock() / CLOCKS_PER_SEC;
    #endif

    if (rank == 0) {
        double pi = 4.0 * global_count / n_total;
        printf("Pi: %f | Time: %f s | Samples: %lld\n", pi, end_time - start_time, n_total);
    }

    #ifdef USE_MPI
        MPI_Finalize();
    #endif
    return 0;
}