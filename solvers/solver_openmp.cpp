#include <iostream>
#include <fstream>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#else
#include <chrono>
#endif

using namespace std;

// праметры и сетка задачи
const int M = 80;
const int N = 80;
const int THREADS = 1;
const double delta = 1e-8;

// задание прямоуголтника охватывающего область задачи  
const double X0 = -3.5, X1 = 3.5;
const double Y0 = -5.5, Y1 = 5.5;

// шаг в сетке
const double hx = (X1 - X0) / M;
const double hy = (Y1 - Y0) / N;

// инициализвция массивов нулями
double w[M+1][N+1], b[M+1][N+1], d[M+1][N+1];
double r[M+1][N+1], z[M+1][N+1], p[M+1][N+1], ap[M+1][N+1];


double timer() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
#endif
}


// функция определяет долю ячейки сетки внутри области задачи
// реализовано засчет деления ячейки на клетки K*K и проверки принадлежности центров каждой клетки области задачи 
double fraction(double x, double y) {
    const int K = 20;
    int count = 0;

    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) {
            double xx = x - hx/2 + (i + 0.5)*hx/K;
            double yy = y - hy/2 + (j + 0.5)*hy/K;
            double t = fabs(yy) - 2;

            if (xx*xx + t*t < 9) count++;
        }
    }
    return double(count)/(K*K);
}

// реализация скалярного произведения и его распараллеливание
double dot(const double a[M+1][N+1], const double c[M+1][N+1]) {
    double sum = 0;
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) reduction(+:sum)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            sum += a[i][j]*c[i][j];
        }
    }
    return sum*hx*hy;
}

// умножение на матрицу: result = A*u.

void apply(const double u[M+1][N+1], double result[M+1][N+1]) {
#ifdef _OPENMP
    #pragma omp parallel for collapse(2)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            result[i][j] = d[i][j]*u[i][j]
                - (u[i-1][j] + u[i+1][j])/(hx*hx)
                - (u[i][j-1] + u[i][j+1])/(hy*hy);
        }
    }
}


//основная программа

int main() {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(THREADS);
#endif
// eps из условия задачи eps = max(hx,hy)**2
    double h = hx;
    if (hy > h) h = hy;
    double eps = h*h;

// инициализация коэффициентов и правой части.
#ifdef _OPENMP
    #pragma omp parallel for collapse(2)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            double x = X0 + i*hx;
            double y = Y0 + j*hy;
            double t = fraction(x, y);
            double q = (1-t)/(eps*eps);
            d[i][j] = 2/(hx*hx) + 2/(hy*hy) + q;
            b[i][j] = t + q*sin(x+y);

            // граничные случаи
            if (i == 1) b[i][j] += sin(X0+y)/(hx*hx);
            if (i == M-1) b[i][j] += sin(X1+y)/(hx*hx);
            if (j == 1) b[i][j] += sin(x+Y0)/(hy*hy);
            if (j == N-1) b[i][j] += sin(x+Y1)/(hy*hy);

            r[i][j] = b[i][j];
            z[i][j] = r[i][j]/d[i][j];
            p[i][j] = z[i][j];
        }
    }
    // начало цикла
    double start = timer();
    double rho = dot(r, z);
    double change = 0;
    int iterations = 0;
    int limit = (M-1)*(N-1);// оганичение на число итераций задается числом неизвестных
    bool converged = (rho == 0);// если невязка уже 0 то итерации не нужны

    // реализация метода сопряженных градиентов с диагональным предобусловливанием.
    while (!converged && iterations < limit) {
        apply(p, ap);
        double alpha = rho/dot(p, ap);
        change = fabs(alpha)*sqrt(dot(p, p));// норма измененния

#ifdef _OPENMP
        #pragma omp parallel for collapse(2)
#endif
        for (int i = 1; i < M; i++) {
            for (int j = 1; j < N; j++) {
                // обновляется решение w и необходимые величины
                w[i][j] += alpha*p[i][j];
                r[i][j] -= alpha*ap[i][j];
                z[i][j] = r[i][j]/d[i][j];
            }
        }
        iterations++;
        double next = dot(r, z);
        // проверка условия останова по дельта
        if (change < delta || next == 0) {
            converged = true;
            break;
        }
        double beta = next/rho;
#ifdef _OPENMP
        #pragma omp parallel for collapse(2)
#endif
        for (int i = 1; i < M; i++) {
            for (int j = 1; j < N; j++) {
                p[i][j] = z[i][j] + beta*p[i][j];
            }
        }
        rho = next;
    }
    double seconds = timer() - start;

    // проверка невязки после окончания итераций.
    apply(w, ap);
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            r[i][j] = b[i][j] - ap[i][j];
        }
    }
    cout << "Параметры решетки (M x N): " << M << " x " << N << endl;
    cout << "Итерации: " << iterations << endl;
    cout << "Время выполнения: " << seconds << " s" << endl;
    cout << "Норма последнего изменения решения: " << change << endl;
    cout << "Относительная невязка: " << sqrt(dot(r,r)/dot(b,b)) << endl;
    cout << "Статус завепшения(1, если условие остановки выполнено, иначе 0): " << converged << endl;
#ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        cout << "Число потоков в OpenMP: " << omp_get_num_threads() << endl;
    }
#else
    cout << "Число потоков: 1 (без OpenMP)" << endl;
#endif

    ofstream file("solution.csv");
    if (!file) {
        cout << "Cannot create solution.csv" << endl;
        return 1;
    }
    file.precision(17);
    file << "x,y,w,inside\n";
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            double x = X0 + i*hx;
            double y = Y0 + j*hy;
            double t = fabs(y)-2;
            bool inside = (x*x + t*t < 9);
            file << x << ',' << y << ',' << w[i][j] << ',' << inside << '\n';
        }
    }
    if (!converged) return 1;
    return 0;
}
