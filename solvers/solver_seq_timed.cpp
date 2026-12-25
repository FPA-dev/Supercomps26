// Последовательный вариант solver_checked.cpp с раздельными замерами.
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

#ifndef GRID_M
#define GRID_M 80
#endif
#ifndef GRID_N
#define GRID_N 80
#endif

const int M = GRID_M, N = GRID_N;
static_assert(M > 1 && N > 1, "The grid must have interior nodes");
const double delta = 1e-8;
const double X0 = -3.5, X1 = 3.5, Y0 = -5.5, Y1 = 5.5;
const double hx = (X1 - X0)/M, hy = (Y1 - Y0)/N;

double w[M+1][N+1], b[M+1][N+1], d[M+1][N+1];
double r[M+1][N+1], z[M+1][N+1], p[M+1][N+1], ap[M+1][N+1];

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

enum Phase { initialization, iterations_phase, completion, phase_count };
enum Operation { coefficients, apply_op, dot_op, update_op, direction_op, residual_op,
                 csv_op, operation_count };
bool profiling = false;
Phase phase = initialization;
double profile_seconds[phase_count][operation_count] = {};

struct Timer {
    Operation operation;
    Clock::time_point start;

    explicit Timer(Operation op) : operation(op) {
        if (profiling) start = Clock::now();
    }
    ~Timer() {
        if (profiling) profile_seconds[phase][operation] += elapsed(start, Clock::now());
    }
};

// Та же оценка доли ячейки, что в последовательной и MPI+CUDA версиях.
double fraction(double x, double y) {
    const int K = 20;
    int count = 0;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            double xx = x - hx/2 + (i + 0.5)*hx/K;
            double yy = y - hy/2 + (j + 0.5)*hy/K;
            double t = std::fabs(yy) - 2;
            if (xx*xx + t*t < 9) ++count;
        }
    }
    return double(count)/(K*K);
}

void prepare_system() {
    Timer timer(coefficients);
    double h = hx > hy ? hx : hy;
    double eps = h*h;
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            double x = X0 + i*hx, y = Y0 + j*hy;
            double t = fraction(x, y), q = (1-t)/(eps*eps);
            d[i][j] = 2/(hx*hx) + 2/(hy*hy) + q;
            b[i][j] = t + q*std::sin(x+y);
            if (i == 1)   b[i][j] += std::sin(X0+y)/(hx*hx);
            if (i == M-1) b[i][j] += std::sin(X1+y)/(hx*hx);
            if (j == 1)   b[i][j] += std::sin(x+Y0)/(hy*hy);
            if (j == N-1) b[i][j] += std::sin(x+Y1)/(hy*hy);
            r[i][j] = b[i][j];
            z[i][j] = r[i][j]/d[i][j];
            p[i][j] = z[i][j];
        }
    }
}

double dot(const double a[M+1][N+1], const double c[M+1][N+1]) {
    Timer timer(dot_op);
    double sum = 0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            sum += a[i][j]*c[i][j];
    return sum*hx*hy;
}

void apply(const double u[M+1][N+1], double result[M+1][N+1]) {
    Timer timer(apply_op);
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            result[i][j] = d[i][j]*u[i][j]
                - (u[i-1][j] + u[i+1][j])/(hx*hx)
                - (u[i][j-1] + u[i][j+1])/(hy*hy);
}

void update(double alpha) {
    Timer timer(update_op);
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            w[i][j] += alpha*p[i][j];
            r[i][j] -= alpha*ap[i][j];
            z[i][j] = r[i][j]/d[i][j];
        }
    }
}

void update_direction(double beta) {
    Timer timer(direction_op);
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            p[i][j] = z[i][j] + beta*p[i][j];
}

void true_residual() {
    Timer timer(residual_op);
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            r[i][j] = b[i][j] - ap[i][j];
}

bool save_solution() {
    Timer timer(csv_op);
    std::ofstream file("solution_seq.csv");
    if (!file) return false;
    file.precision(17);
    file << "x,y,w,inside\n";
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            double x = X0 + i*hx, y = Y0 + j*hy;
            double t = std::fabs(y) - 2;
            file << x << ',' << y << ',' << w[i][j] << ',' << (x*x+t*t < 9) << '\n';
        }
    }
    file.close();
    return bool(file);
}

int main(int argc, char **argv) {
    const auto full_start = Clock::now();
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--profile") == 0) profiling = true;
    prepare_system();
    const auto initialization_end = Clock::now();
    phase = iterations_phase;

    double rho = dot(r, z);
    double change = 0;
    int iterations = 0;
    const int limit = (M-1)*(N-1);
    bool converged = (rho == 0);
    while (!converged && iterations < limit) {
        apply(p, ap);
        double alpha = rho/dot(p, ap);
        change = std::fabs(alpha)*std::sqrt(dot(p, p));
        update(alpha);
        ++iterations;
        double next = dot(r, z);
        if (change < delta || next == 0) {
            converged = true;
            break;
        }
        update_direction(next/rho);
        rho = next;
    }
    const auto iterations_end = Clock::now();
    phase = completion;

    apply(w, ap);
    true_residual();
    double rr = dot(r, r), bb = dot(b, b);
    double residual = bb > 0 ? std::sqrt(rr/bb) : std::sqrt(rr);
    bool saved = save_solution();
    const auto full_end = Clock::now();

    std::cout << std::setprecision(10)
              << "Параметры решетки (M x N): " << M << " x " << N << '\n'
              << "Итерации: " << iterations << '\n'
              << "Время выполнения: " << elapsed(initialization_end, iterations_end) << " s\n"
              << "Норма последнего изменения решения: " << change << '\n'
              << "Относительная невязка: " << residual << '\n'
              << "Статус завершения: " << converged << '\n'
              << "Число потоков: 1 (без MPI и OpenMP)\n"
              << "Время инициализации: " << elapsed(full_start, initialization_end) << " s\n"
              << "Время завершения: " << elapsed(iterations_end, full_end) << " s\n"
              << "Полное время: " << elapsed(full_start, full_end) << " s\n";
    if (profiling) {
        const char *names[] = {
            "CPU: coefficients", "CPU: apply", "CPU: dot", "CPU: update",
            "CPU: direction", "CPU: true_residual", "CSV: write"
        };
        static_assert(sizeof(names)/sizeof(names[0]) == operation_count,
                      "One label is needed for each metric");
        std::cout << "\nProfile (seconds):\n"
                  << "Operation\tInitialization\tIterations\tCompletion\n"
                  << std::scientific << std::setprecision(6);
        for (int op = 0; op < operation_count; ++op)
            std::cout << names[op] << '\t' << profile_seconds[initialization][op] << '\t'
                      << profile_seconds[iterations_phase][op] << '\t'
                      << profile_seconds[completion][op] << '\n';
    }
    if (!saved) std::cerr << "Не удалось записать solution_seq.csv\n";
    return converged && saved ? 0 : 1;
}
