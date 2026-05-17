#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <getopt.h>
#include <mpi.h>
#include "common.h"
#include "mpi_topology.h"
#include "solver.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void apply_dirichlet(Grid2D *grid, double *u) {
    int lda = grid->alloc_ny;
    // Left
    if (grid->nbr_left == MPI_PROC_NULL)
        for (int i = 0; i < grid->alloc_nx; i++) u[i*lda + 0] = 0.0;
    // Right
    if (grid->nbr_right == MPI_PROC_NULL)
        for (int i = 0; i < grid->alloc_nx; i++) u[i*lda + (grid->local_ny+1)] = 0.0;
    // Bottom
    if (grid->nbr_bottom == MPI_PROC_NULL)
        for (int j = 0; j < grid->alloc_ny; j++) u[0*lda + j] = 0.0;
    // Top
    if (grid->nbr_top == MPI_PROC_NULL)
        for (int j = 0; j < grid->alloc_ny; j++) u[(grid->local_nx+1)*lda + j] = 1.0;
}

double compute_omega(int nx, int ny) {
    int N = (nx > ny) ? nx : ny;   // 取较大维度
    return 2.0 / (1.0 + sin(M_PI / (N + 1)));
}

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int Nx = 0, Ny = 0;
    int max_iter = 10000;
    double tol = 1e-6;
    int manual_dims = 0;
    int px = 0, py = 0;
    char *save_path = NULL;
    int use_cg = 0;

    static struct option long_options[] = {
        {"max-iter", required_argument, 0, 'i'},
        {"tol",      required_argument, 0, 't'},
        {"px",       required_argument, 0, 'x'},
        {"py",       required_argument, 0, 'y'},
        {"save",     required_argument, 0, 's'},
        {"cg",       no_argument,       0, 'c'},
        {"help",     no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "i:t:x:y:s:ch", long_options, NULL)) != -1) {
        switch (opt) {
            case 'i': max_iter = atoi(optarg); break;
            case 't': tol = atof(optarg); break;
            case 'x': px = atoi(optarg); manual_dims = 1; break;
            case 'y': py = atoi(optarg); break;  /* px 和 py 通常成对出现，但可独立指定，后面会检查 */
            case 's': save_path = optarg; break;
            case 'c': use_cg = 1; break;
            case 'h':
            default:
                if (MPI_COMM_WORLD != MPI_COMM_NULL) {
                    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                    if (rank == 0) {
                        printf("Usage: %s Nx Ny [--max-iter N] [--tol T] [--px P] [--py Q] [--save FILE]\n", argv[0]);
                        printf("  Nx, Ny : global grid dimensions (required positional arguments)\n");
                        printf("  --max-iter N : max iterations (default 10000)\n");
                        printf("  --tol T      : convergence tolerance (default 1e-6)\n");
                        printf("  --px P --py Q: manual process grid (both required if one given)\n");
                        printf("  --save FILE  : save solution to FILE (if omitted, no output)\n");
                        printf("  --cg         : use Conjugate Gradient instead of SOR\n");
                    }
                }
                MPI_Finalize();
                return 1;
        }
    }

    if (optind + 2 != argc) {
        if (MPI_COMM_WORLD != MPI_COMM_NULL) {
            int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (rank == 0)
                fprintf(stderr, "Error: need exactly two grid dimensions Nx Ny\n");
        }
        MPI_Finalize();
        return 1;
    }
    Nx = atoi(argv[optind]);
    Ny = atoi(argv[optind + 1]);

    if (manual_dims && py == 0) {
        if (MPI_COMM_WORLD != MPI_COMM_NULL) {
            int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (rank == 0)
                fprintf(stderr, "Error: if --px is given, --py is also required\n");
        }
        MPI_Finalize();
        return 1;
    }

    Grid2D grid;
    if (manual_dims)
        init_mpi_topology_manual(&grid, Nx, Ny, px, py);
    else
        init_mpi_topology_auto(&grid, Nx, Ny);

    double *u = (double *)calloc(grid.alloc_nx * grid.alloc_ny, sizeof(double));
    if (!u) {
        fprintf(stderr, "Memory allocation failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    apply_dirichlet(&grid, u);

    MPI_Barrier(grid.cart_comm);
    double t_start = MPI_Wtime();
    
    int iters;
    if (use_cg) {
        iters = CG_solver(&grid, u, max_iter, tol);
    } else {
        double omega = compute_omega(Nx, Ny);
        iters = SOR_solver(&grid, u, omega, max_iter, tol);
    }
    double t_end = MPI_Wtime();
    if (grid.rank == 0) {
        printf("Solver converged in %d iterations.\n", iters);
        printf("Wall time: %.4f s\n", t_end - t_start);
    }
    
    if (save_path != NULL) {
        if (grid.rank == 0) printf("Writing solution to %s ...\n", save_path);
        write_solution_mpiio(&grid, u, save_path);
    }

    free(u);
    free_mpi_topology(&grid);
    MPI_Finalize();
    return 0;
}