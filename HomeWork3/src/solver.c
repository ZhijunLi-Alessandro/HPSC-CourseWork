#include "solver.h"
#include "mpi_topology.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

static double update_inner(Grid2D *grid, double *u, double omega, int color) {
    int lda = grid->alloc_ny;
    double local_diff = 0.0;
    int start_i = grid->start_i;
    int start_j = grid->start_j;

    int i_start = (grid->local_nx > 2) ? 2 : 1;
    int i_end   = (grid->local_nx > 2) ? grid->local_nx - 1 : grid->local_nx;
    int j_start = (grid->local_ny > 2) ? 2 : 1;
    int j_end   = (grid->local_ny > 2) ? grid->local_ny - 1 : grid->local_ny;

    #pragma omp parallel for reduction(+:local_diff) collapse(2)
    for (int i = i_start; i <= i_end; i++) {
        for (int j = j_start; j <= j_end; j++) {
            int gi = start_i + i - 1;
            int gj = start_j + j - 1;
            if ((gi + gj) % 2 != color) continue;

            int idx = i * lda + j;
            double u_old = u[idx];
            double u_new = 0.25 * (u[idx - lda] + u[idx + lda] +
                                   u[idx - 1]   + u[idx + 1]);
            u[idx] = (1.0 - omega) * u_old + omega * u_new;
            double diff = u[idx] - u_old;
            local_diff += diff * diff;
        }
    }
    return local_diff;
}

static double update_boundary(Grid2D *grid, double *u, double omega, int color) {
    int lda = grid->alloc_ny;
    double local_diff = 0.0;
    int start_i = grid->start_i;
    int start_j = grid->start_j;
    int nx = grid->local_nx;
    int ny = grid->local_ny;

    #define UPDATE_POINT(i, j) do { \
        int gi = start_i + (i) - 1; \
        int gj = start_j + (j) - 1; \
        if ((gi + gj) % 2 == color) { \
            int idx = (i) * lda + (j); \
            double u_old = u[idx]; \
            double u_new = 0.25 * (u[idx - lda] + u[idx + lda] + \
                                   u[idx - 1]   + u[idx + 1]); \
            u[idx] = (1.0 - omega) * u_old + omega * u_new; \
            double diff = u[idx] - u_old; \
            local_diff += diff * diff; \
        } \
    } while(0)

    #pragma omp parallel for reduction(+:local_diff)
    for (int j = 1; j <= ny; j++) {
        UPDATE_POINT(nx, j);
    }
    #pragma omp parallel for reduction(+:local_diff)
    for (int j = 1; j <= ny; j++) {
        UPDATE_POINT(1, j);
    }
    #pragma omp parallel for reduction(+:local_diff)
    for (int i = 2; i < nx; i++) {
        UPDATE_POINT(i, 1);
    }
    #pragma omp parallel for reduction(+:local_diff)
    for (int i = 2; i < nx; i++) {
        UPDATE_POINT(i, ny);
    }
    #undef UPDATE_POINT
    
    return local_diff;
}

int SOR_solver(Grid2D *grid, double *u, double omega, int max_iter, double tol) {
    int iter;
    MPI_Request reqs[8];
    int nreqs;

    for (iter = 0; iter < max_iter; iter++) {
        double local_diff = 0.0;

        nreqs = halo_start(grid, u, reqs);
        local_diff += update_inner(grid, u, omega, 0);
        halo_wait(nreqs, reqs);
        local_diff += update_boundary(grid, u, omega, 0);

        nreqs = halo_start(grid, u, reqs);
        local_diff += update_inner(grid, u, omega, 1);
        halo_wait(nreqs, reqs);
        local_diff += update_boundary(grid, u, omega, 1);

        if (iter % 10 == 0) {
            double global_diff;
            MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_SUM,
                          grid->cart_comm);
            global_diff = sqrt(global_diff / (grid->global_nx * grid->global_ny));
            if (grid->rank == 0)
                printf("SOR iter %5d  residual = %e\n", iter, global_diff);
            if (global_diff < tol) {
                iter++;
                break;
            }
        }
    }
    return iter;
}

static void compute_Ap(Grid2D *grid, double *p, double *Ap) {
    int lda = grid->alloc_ny;
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= grid->local_nx; i++) {
        for (int j = 1; j <= grid->local_ny; j++) {
            int idx = i * lda + j;
            Ap[idx] = -4.0 * p[idx]
                      + p[idx - lda] + p[idx + lda]
                      + p[idx - 1]   + p[idx + 1];
        }
    }
}

int CG_solver(Grid2D *grid, double *u, int max_iter, double tol) {
    int N_total = grid->global_nx * grid->global_ny;
    int lda = grid->alloc_ny;
    int size = grid->alloc_nx * grid->alloc_ny;

    double *r  = (double *)calloc(size, sizeof(double));
    double *p  = (double *)calloc(size, sizeof(double));
    double *Ap = (double *)calloc(size, sizeof(double));
    if (!r || !p || !Ap) {
        fprintf(stderr, "CG memory allocation failed\n");
        MPI_Abort(grid->cart_comm, 1);
    }

    // Initial Residual
    halo_exchange(grid, u);
    compute_Ap(grid, u, Ap);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= grid->local_nx; i++) {
        for (int j = 1; j <= grid->local_ny; j++) {
            int idx = i * lda + j;
            r[idx] = -Ap[idx];
            p[idx] = r[idx];
        }
    }

    double rsold_local = 0.0;
    #pragma omp parallel for reduction(+:rsold_local) collapse(2)
    for (int i = 1; i <= grid->local_nx; i++) {
        for (int j = 1; j <= grid->local_ny; j++) {
            int idx = i * lda + j;
            rsold_local += r[idx] * r[idx];
        }
    }
    double rsold;
    MPI_Allreduce(&rsold_local, &rsold, 1, MPI_DOUBLE, MPI_SUM, grid->cart_comm);

    int iter;
    for (iter = 0; iter < max_iter; iter++) {
        halo_exchange(grid, p);
        compute_Ap(grid, p, Ap);

        double pAp_local = 0.0;
        #pragma omp parallel for reduction(+:pAp_local) collapse(2)
        for (int i = 1; i <= grid->local_nx; i++) {
            for (int j = 1; j <= grid->local_ny; j++) {
                int idx = i * lda + j;
                pAp_local += p[idx] * Ap[idx];
            }
        }
        double pAp;
        MPI_Allreduce(&pAp_local, &pAp, 1, MPI_DOUBLE, MPI_SUM, grid->cart_comm);

        double alpha = rsold / pAp;

        double rsnew_local = 0.0;
        #pragma omp parallel for reduction(+:rsnew_local) collapse(2)
        for (int i = 1; i <= grid->local_nx; i++) {
            for (int j = 1; j <= grid->local_ny; j++) {
                int idx = i * lda + j;
                u[idx] += alpha * p[idx];
                r[idx] -= alpha * Ap[idx];
                rsnew_local += r[idx] * r[idx];
            }
        }
        double rsnew;
        MPI_Allreduce(&rsnew_local, &rsnew, 1, MPI_DOUBLE, MPI_SUM, grid->cart_comm);

        double residual_norm = sqrt(rsnew / N_total);
        if (grid->rank == 0 && iter % 10 == 0)
            printf("CG iter %5d  residual = %e\n", iter, residual_norm);

        if (residual_norm < tol) {
            iter++;
            break;
        }

        double beta = rsnew / rsold;
        #pragma omp parallel for collapse(2)
        for (int i = 1; i <= grid->local_nx; i++) {
            for (int j = 1; j <= grid->local_ny; j++) {
                int idx = i * lda + j;
                p[idx] = r[idx] + beta * p[idx];
            }
        }
        rsold = rsnew;
    }

    free(r);
    free(p);
    free(Ap);
    return iter;
}

void write_solution_mpiio(Grid2D *grid, double *u, const char *filename) {
    MPI_File fh;
    MPI_File_open(grid->cart_comm, filename,
                  MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);

    int lda = grid->alloc_ny;
    int gsizes[2] = {grid->global_nx, grid->global_ny};
    int lsizes[2] = {grid->local_nx, grid->local_ny};
    int starts[2] = {grid->start_i, grid->start_j};

    // Create a subarray type describing the view of this process in the global 2D array.
    MPI_Datatype filetype;
    MPI_Type_create_subarray(2, gsizes, lsizes, starts,
                             MPI_ORDER_C, MPI_DOUBLE, &filetype);
    MPI_Type_commit(&filetype);

    // Set the file view so that each process writes to its own region.
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);

    // Pack interior points (excluding ghost cells) into a contiguous buffer.
    double *local_data = (double *)malloc(lsizes[0] * lsizes[1] * sizeof(double));
    for (int i = 0; i < grid->local_nx; i++)
        for (int j = 0; j < grid->local_ny; j++)
            local_data[i * grid->local_ny + j] = u[(i + 1) * lda + (j + 1)];

    // Parallel write of the local buffer into the file.
    MPI_File_write_all(fh, local_data, lsizes[0] * lsizes[1], MPI_DOUBLE,
                       MPI_STATUS_IGNORE);
    free(local_data);

    MPI_File_close(&fh);
    MPI_Type_free(&filetype);
}