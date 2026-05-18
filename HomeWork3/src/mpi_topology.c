#include "mpi_topology.h"
#include <stdio.h>

static void compute_distribution(int global, int dim, int coord,
                                 int *local, int *start) {
    int base = global / dim;
    int rem  = global % dim;
    if (coord < rem) {
        *local = base + 1;
        *start = coord * (base + 1);
    } else {
        *local = base;
        *start = rem * (base + 1) + (coord - rem) * base;
    }
}

static void setup_topology_common(Grid2D *grid, int *dims)
{
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &grid->cart_comm);
    MPI_Cart_coords(grid->cart_comm, grid->rank, 2, grid->coords);

    compute_distribution(grid->global_nx, dims[0], grid->coords[0],
                         &grid->local_nx, &grid->start_i);
    compute_distribution(grid->global_ny, dims[1], grid->coords[1],
                         &grid->local_ny, &grid->start_j);

    grid->alloc_nx = grid->local_nx + 2;
    grid->alloc_ny = grid->local_ny + 2;

    MPI_Cart_shift(grid->cart_comm, 0, 1, &grid->nbr_bottom, &grid->nbr_top);
    MPI_Cart_shift(grid->cart_comm, 1, 1, &grid->nbr_left, &grid->nbr_right);

    MPI_Type_vector(grid->local_nx, 1, grid->alloc_ny, MPI_DOUBLE, &grid->column_type);
    MPI_Type_commit(&grid->column_type);

    if (grid->rank == 0)
        printf("Process grid: %d x %d\n", dims[0], dims[1]);
}

void init_mpi_topology_auto(Grid2D *grid, int global_nx, int global_ny)
{
    grid->global_nx = global_nx;
    grid->global_ny = global_ny;
    MPI_Comm_rank(MPI_COMM_WORLD, &grid->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &grid->size);

    int dims[2] = {0, 0};
    MPI_Dims_create(grid->size, 2, dims);
    setup_topology_common(grid, dims);
}

void init_mpi_topology_manual(Grid2D *grid, int global_nx, int global_ny, int px, int py)
{
    grid->global_nx = global_nx;
    grid->global_ny = global_ny;
    MPI_Comm_rank(MPI_COMM_WORLD, &grid->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &grid->size);

    if (px * py != grid->size) {
        if (grid->rank == 0)
            fprintf(stderr, "Error: px*py (%d*%d) != np (%d)\n", px, py, grid->size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int dims[2] = {px, py};
    setup_topology_common(grid, dims);
}

void halo_exchange(Grid2D *grid, double *u) {
    int lda = grid->alloc_ny;
    MPI_Request reqs[8];
    int n = 0;

    // Recieve First
    if (grid->nbr_top != MPI_PROC_NULL) {
        MPI_Irecv(&u[(grid->local_nx + 1) * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_top, 0, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_bottom != MPI_PROC_NULL) {
        MPI_Irecv(&u[0 * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_bottom, 1, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_right != MPI_PROC_NULL) {
        MPI_Irecv(&u[1 * lda + (grid->local_ny + 1)], 1, grid->column_type,
                  grid->nbr_right, 2, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_left != MPI_PROC_NULL) {
        MPI_Irecv(&u[1 * lda + 0], 1, grid->column_type,
                  grid->nbr_left, 3, grid->cart_comm, &reqs[n++]);
    }

    if (grid->nbr_top != MPI_PROC_NULL) {
        MPI_Isend(&u[grid->local_nx * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_top, 1, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_bottom != MPI_PROC_NULL) {
        MPI_Isend(&u[1 * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_bottom, 0, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_right != MPI_PROC_NULL) {
        MPI_Isend(&u[1 * lda + grid->local_ny], 1, grid->column_type,
                  grid->nbr_right, 3, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_left != MPI_PROC_NULL) {
        MPI_Isend(&u[1 * lda + 1], 1, grid->column_type,
                  grid->nbr_left, 2, grid->cart_comm, &reqs[n++]);
    }

    MPI_Waitall(n, reqs, MPI_STATUSES_IGNORE);
}

int halo_start(Grid2D *grid, double *u, MPI_Request *reqs) {
    int lda = grid->alloc_ny;
    int n = 0;

    if (grid->nbr_top != MPI_PROC_NULL) {
        MPI_Irecv(&u[(grid->local_nx + 1) * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_top, 0, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_bottom != MPI_PROC_NULL) {
        MPI_Irecv(&u[0 * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_bottom, 1, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_right != MPI_PROC_NULL) {
        MPI_Irecv(&u[1 * lda + (grid->local_ny + 1)], 1, grid->column_type,
                  grid->nbr_right, 2, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_left != MPI_PROC_NULL) {
        MPI_Irecv(&u[1 * lda + 0], 1, grid->column_type,
                  grid->nbr_left, 3, grid->cart_comm, &reqs[n++]);
    }

    if (grid->nbr_top != MPI_PROC_NULL) {
        MPI_Isend(&u[grid->local_nx * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_top, 1, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_bottom != MPI_PROC_NULL) {
        MPI_Isend(&u[1 * lda + 1], grid->local_ny, MPI_DOUBLE,
                  grid->nbr_bottom, 0, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_right != MPI_PROC_NULL) {
        MPI_Isend(&u[1 * lda + grid->local_ny], 1, grid->column_type,
                  grid->nbr_right, 3, grid->cart_comm, &reqs[n++]);
    }
    if (grid->nbr_left != MPI_PROC_NULL) {
        MPI_Isend(&u[1 * lda + 1], 1, grid->column_type,
                  grid->nbr_left, 2, grid->cart_comm, &reqs[n++]);
    }
    return n;
}

void halo_wait(int n, MPI_Request *reqs) {
    MPI_Waitall(n, reqs, MPI_STATUSES_IGNORE);
}

void free_mpi_topology(Grid2D *grid) {
    MPI_Type_free(&grid->column_type);
    if (grid->cart_comm != MPI_COMM_NULL)
    MPI_Comm_free(&grid->cart_comm);
}