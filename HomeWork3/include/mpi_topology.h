#ifndef MPI_TOPOLOGY_H
#define MPI_TOPOLOGY_H

#include "common.h"

void init_mpi_topology_auto(Grid2D *grid, int global_nx, int global_ny);
void init_mpi_topology_manual(Grid2D *grid, int global_nx, int global_ny, int px, int py);
void halo_exchange(Grid2D *grid, double *u);
int halo_start(Grid2D *grid, double *u, MPI_Request *reqs);
void halo_wait(int n, MPI_Request *reqs);
void free_mpi_topology(Grid2D *grid);

#endif