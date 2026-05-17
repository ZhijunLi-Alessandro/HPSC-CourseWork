#include <fftgauss.h>

void test_fftgauss_accuracy() {
    int N=256;
    fftw_complex *in = (fftw_complex*) fftw_malloc(N * sizeof(fftw_complex));
    fftw_complex *out = (fftw_complex*) fftw_malloc(N * sizeof(fftw_complex));

    fftw_plan p = fftw_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_ESTIMATE);

    double L = 10.0;
    double dx = L / N;
    double a = 1.0;
    double x_coords[256], mag;

    for (int i = 0; i < N; i++) {
        double x = -L / 2.0 + i * dx;
        x_coords[i] = x;
        in[i][0] = exp(-a * x * x);
        in[i][1] = 0.0;
    }

    fftw_execute(p);

    if (system("mkdir -p data") != 0) {
        perror("Failed to create directory\n");
        return;
    }
    FILE *fp = fopen("data/fft_result.csv", "w");
    if (fp == NULL) {
        perror("Can not open file\n");
        return;
    }
    fprintf(fp, "x, amplitude, k, magnitude\n");
    for (int i = 0; i < N; i++) {
        mag = sqrt(out[i][0] * out[i][0] + out[i][1] * out[i][1]);
        fprintf(fp, "%.6f, %.6f, %d, %.6f\n", x_coords[i], in[i][0], i, mag);
    }
    fclose(fp);

    printf("FFT Results (first 5 components):\n");
    for (int i = 0; i < 5; i++) {
        mag = sqrt(out[i][0] * out[i][0] + out[i][1] * out[i][1]);
        printf("Freq[%d]: Mag = %f\n", i, mag);
    }

    fftw_destroy_plan(p);
    fftw_free(in);
    fftw_free(out);

    return;
}

void test_fftgauss_efficiency(int N) {
    fftw_complex *in = (fftw_complex*) fftw_malloc(N * sizeof(fftw_complex));
    fftw_complex *out = (fftw_complex*) fftw_malloc(N * sizeof(fftw_complex));
    clock_t start, end;

    fftw_plan p = fftw_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_MEASURE);
    
    double L = 10.0;
    double dx = L / N;
    double a = 1.0;
    
    for (int i = 0; i < N; i++) {
        double x = -L / 2.0 + i * dx;
        in[i][0] = exp(-a * x * x);
        in[i][1] = 0.0;
    }
    
    start = clock();
    for (int i = 0; i < 100; i++) {
        fftw_execute(p);
    }
    end = clock();
    
    double time = ((double) (end - start)) / CLOCKS_PER_SEC / 100;
    printf("Average Time: %.8f\n", time);
    
    fftw_destroy_plan(p);
    fftw_free(in);
    fftw_free(out);
    return;
}