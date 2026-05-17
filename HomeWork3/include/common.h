#ifndef COMMON_H
#define COMMON_H

#include <mpi.h>

typedef struct {
    int global_nx, global_ny;

    // Without Ghost Cells
    int local_nx, local_ny;

    // With Ghost Cells
    int alloc_nx, alloc_ny;

    // Start global incides
    int start_i, start_j;

    // MPI topology information
    MPI_Comm cart_comm;
    int rank;
    int size;
    int coords[2];  // coords[0] -> x, coords[1] -> y

    int nbr_left, nbr_right;
    int nbr_top, nbr_bottom;

    // MPI derived data type for column exchange
    MPI_Datatype column_type;
} Grid2D;

#endif