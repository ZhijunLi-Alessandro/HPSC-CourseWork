#ifndef SOLVER_H
#define SOLVER_H

#include "common.h"

// double update_red_black_sor(Grid2D *grid, double *u, double omega, int color);
int SOR_solver(Grid2D *grid, double *u, double omega, int max_iter, double tol);
int CG_solver(Grid2D *grid, double *u, int max_iter, double tol);
void write_solution_mpiio(Grid2D *grid, double *u, const char *filename);

#endif