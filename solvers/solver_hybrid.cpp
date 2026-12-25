// Учебная гибридная версия MPI + OpenMP, C++11.
#include <iostream>
#include <fstream>
#include <cmath>
#include <vector>
#include <mpi.h>
#include <omp.h>
using namespace std;

// Изменение сетки требует повторной компиляции.
const int M = 80, N = 80;
const int THREADS = 4; // Число потоков В КАЖДОМ процессе.
const double delta = 1e-8;
const double X0 = -3.5, X1 = 3.5, Y0 = -5.5, Y1 = 5.5;
const double hx = (X1-X0)/M, hy = (Y1-Y0)/N;

int rank_id, processes, nx, ny, sx, sy;
int left_rank, right_rank, bottom_rank, top_rank;
MPI_Comm grid;
MPI_Datatype column;
vector<double> w, b, d, r, z, p, ap;

// Локальные индексы 1..nx, 1..ny; края 0 и nx+1/ny+1 -- ореол.
int id(int i, int j) {
    return i * (ny + 2) + j;
}

// Делим узлы одного направления между процессами.
void block(int total, int parts, int coord, int &size, int &start) {
    int base = total / parts;
    int rest = total % parts;

    size = base;
    if (coord < rest) {
        size = size + 1;
    }

    int extra = rest;
    if (coord < rest) {
        extra = coord;
    }
    start = 1 + coord * base + extra;
}

// Перебираем варианты расположения процессов.
// Лучший блок -- тот, у которого отношение длинной стороны к короткой меньше.
bool choose_grid(int dims[2]) {
    double best = 1e100;
    bool found = false;

    for (int px = 1; px <= processes; px++) {
        if (processes % px != 0) {
            continue;
        }
        int py = processes / px;

        int minx = (M - 1) / px;
        int maxx = minx;
        if ((M - 1) % px != 0) {
            maxx = maxx + 1;
        }

        int miny = (N - 1) / py;
        int maxy = miny;
        if ((N - 1) % py != 0) {
            maxy = maxy + 1;
        }

        if (minx == 0 || miny == 0) {
            continue;
        }
        // Допуск одного узла из-за округления: например, 79 = 40 + 39.
        if (maxy > 2 * minx + 1 || maxx > 2 * miny + 1) {
            continue;
        }

        double width = double(M - 1) / px;
        double height = double(N - 1) / py;
        double score;
        if (width >= height) {
            score = width / height;
        } else {
            score = height / width;
        }

        if (score < best) {
            best = score;
            dims[0] = px;
            dims[1] = py;
            found = true;
        }
    }
    return found;
}

// Доля ячейки внутри области: проверяем центры 20 x 20 маленьких клеток.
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


// Общая сумма по всем процессам. Ореолы в сумму не входят.
double dot(const vector<double> &a, const vector<double> &c) {
    double local=0, sum=0;
    #pragma omp parallel for collapse(2) reduction(+:local)
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            int k = id(i, j);
            local = local + a[k] * c[k];
        }
    }
    MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, grid);
    return sum*hx*hy;
}

// Получаем значения соседей в дополнительные края массива.
void exchange(vector<double> &u) {
    // Отправить левый край, получить правый ореол.
    MPI_Sendrecv(&u[id(1,1)], ny, MPI_DOUBLE, left_rank, 0,
                 &u[id(nx+1,1)], ny, MPI_DOUBLE, right_rank, 0,
                 grid, MPI_STATUS_IGNORE);
    // Отправить правый край, получить левый ореол.
    MPI_Sendrecv(&u[id(nx,1)], ny, MPI_DOUBLE, right_rank, 1,
                 &u[id(0,1)], ny, MPI_DOUBLE, left_rank, 1,
                 grid, MPI_STATUS_IGNORE);
    // Отправить нижний край, получить верхний ореол.
    MPI_Sendrecv(&u[id(1,1)], 1, column, bottom_rank, 2,
                 &u[id(1,ny+1)], 1, column, top_rank, 2,
                 grid, MPI_STATUS_IGNORE);
    // Отправить верхний край, получить нижний ореол.
    MPI_Sendrecv(&u[id(1,ny)], 1, column, top_rank, 3,
                 &u[id(1,0)], 1, column, bottom_rank, 3,
                 grid, MPI_STATUS_IGNORE);
}

void apply(vector<double> &u, vector<double> &result) {
    exchange(u); // MPI вызывает только основной поток.
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++) {
        for (int j=1; j<=ny; j++) {
            result[id(i,j)] = d[id(i,j)]*u[id(i,j)]
                -(u[id(i-1,j)]+u[id(i+1,j)])/(hx*hx)
                -(u[id(i,j-1)]+u[id(i,j+1)])/(hy*hy);
        }
    }
}

// Процесс 0 собирает только итоговое решение и пишет один CSV.
void save_solution(int dims[2]) {
    vector<double> local(nx*ny);
    int k = 0;
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            local[k] = w[id(i,j)];
            k++;
        }
    }
    if (rank_id != 0) {
        MPI_Send(local.data(), nx*ny, MPI_DOUBLE, 0, 10, grid);
        return;
    }
    vector<double> all((M-1)*(N-1));
    for (int proc=0; proc<processes; proc++) {
        int coords[2], bx, by, startx, starty;
        MPI_Cart_coords(grid, proc, 2, coords);
        block(M-1,dims[0],coords[0],bx,startx);
        block(N-1,dims[1],coords[1],by,starty);
        vector<double> values(bx*by);
        if (proc == 0) {
            values = local;
        } else {
            MPI_Recv(values.data(), bx*by, MPI_DOUBLE, proc, 10,
                     grid, MPI_STATUS_IGNORE);
        }
        for (int i = 0; i < bx; i++) {
            for (int j = 0; j < by; j++) {
                int global_i = startx + i;
                int global_j = starty + j;
                int global_index = (global_i - 1) * (N - 1) + global_j - 1;
                int local_index = i * by + j;
                all[global_index] = values[local_index];
            }
        }
    }
    ofstream file("solution.csv");
    if (!file) {
        cerr << "Не удалось создать solution.csv" << endl;
        MPI_Abort(grid, 1);
    }
    file.precision(17);
    file << "x,y,w,inside\n";
    for (int i=1; i<M; i++) {
        for (int j=1; j<N; j++) {
            double x=X0+i*hx, y=Y0+j*hy, t=fabs(y)-2;
            file << x << ',' << y << ',' << all[(i-1)*(N-1)+j-1]
                 << ',' << (x*x+t*t<9) << '\n';
        }
    }
    file.close();
    if (!file) MPI_Abort(grid, 1);
}

int main(int argc, char **argv) {
    // MPI вызывается только потоком, выполнившим инициализацию.
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_id);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank_id == 0) {
            cerr << "MPI не поддерживает MPI_THREAD_FUNNELED" << endl;
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(THREADS);

    // Проверяем фактическое число потоков во всех процессах.
    int actual_threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }
    int min_threads, max_threads;
    MPI_Allreduce(&actual_threads, &min_threads, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&actual_threads, &max_threads, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);

    int dims[2], periods[2]={0,0}, coords[2];
    if (!choose_grid(dims)) {
        if (rank_id==0) cerr << "Для этой сетки и числа процессов нет допустимого разбиения" << endl;
        MPI_Finalize();
        return 1;
    }
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&grid);
    MPI_Cart_coords(grid,rank_id,2,coords);
    MPI_Cart_shift(grid,0,1,&left_rank,&right_rank);
    MPI_Cart_shift(grid,1,1,&bottom_rank,&top_rank);
    block(M-1,dims[0],coords[0],nx,sx);
    block(N-1,dims[1],coords[1],ny,sy);
    int size=(nx+2)*(ny+2);
    w.assign(size, 0);
    b.assign(size, 0);
    d.assign(size, 0);
    r.assign(size, 0);
    z.assign(size, 0);
    p.assign(size, 0);
    ap.assign(size, 0);
    MPI_Type_vector(nx,1,ny+2,MPI_DOUBLE,&column);
    MPI_Type_commit(&column);
// eps из условия задачи eps = max(hx,hy)**2
    double h = hx;
    if (hy > h) h = hy;
    double eps = h*h;

// инициализация коэффициентов и правой части.
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            int gi = sx+i-1, gj = sy+j-1;
            double x = X0 + gi*hx;
            double y = Y0 + gj*hy;
            double t = fraction(x, y);
            double q = (1-t)/(eps*eps);
            d[id(i,j)] = 2/(hx*hx) + 2/(hy*hy) + q;
            b[id(i,j)] = t + q*sin(x+y);

            // граничные случаи
            if (gi == 1) b[id(i,j)] += sin(X0+y)/(hx*hx);
            if (gi == M-1) b[id(i,j)] += sin(X1+y)/(hx*hx);
            if (gj == 1) b[id(i,j)] += sin(x+Y0)/(hy*hy);
            if (gj == N-1) b[id(i,j)] += sin(x+Y1)/(hy*hy);

            r[id(i,j)] = b[id(i,j)];
            z[id(i,j)] = r[id(i,j)]/d[id(i,j)];
            p[id(i,j)] = z[id(i,j)];
        }
    }
    // начало цикла
    MPI_Barrier(grid);
    double start = MPI_Wtime();
    double rho = dot(r, z);
    double change = 0;
    int iterations = 0;
    int limit = (M-1)*(N-1);// ограничение на число итераций задается числом неизвестных
    bool converged = (rho == 0);// если невязка уже 0 то итерации не нужны

    // реализация метода сопряженных градиентов с диагональным предобусловливанием.
    while (!converged && iterations < limit) {
        apply(p, ap);
        double alpha = rho/dot(p, ap);
        change = fabs(alpha)*sqrt(dot(p, p));// норма изменения

        #pragma omp parallel for collapse(2)
        for (int i = 1; i <= nx; i++) {
            for (int j = 1; j <= ny; j++) {
                // обновляется решение w и необходимые величины
                w[id(i,j)] += alpha*p[id(i,j)];
                r[id(i,j)] -= alpha*ap[id(i,j)];
                z[id(i,j)] = r[id(i,j)]/d[id(i,j)];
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
        #pragma omp parallel for collapse(2)
        for (int i = 1; i <= nx; i++) {
            for (int j = 1; j <= ny; j++) {
                p[id(i,j)] = z[id(i,j)] + beta*p[id(i,j)];
            }
        }
        rho = next;
    }
    double local_seconds = MPI_Wtime() - start;
    double seconds=0;
    MPI_Reduce(&local_seconds,&seconds,1,MPI_DOUBLE,MPI_MAX,0,grid);

    // проверка невязки после окончания итераций.
    apply(w, ap);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            r[id(i,j)] = b[id(i,j)] - ap[id(i,j)];
        }
    }

    // Коллективные операции вызывают ВСЕ процессы, печатает только нулевой.
    double rr = dot(r, r);
    double bb = dot(b, b);
    double residual;
    if (bb > 0) {
        residual = sqrt(rr / bb);
    } else {
        residual = sqrt(rr);
    }
    if (rank_id==0) {
        cout << "Параметры решетки (M x N): " << M << " x " << N << endl;
        cout << "Итерации: " << iterations << endl;
        cout << "Время выполнения: " << seconds << " s" << endl;
        cout << "Норма последнего изменения решения: " << change << endl;
        cout << "Относительная невязка: " << residual << endl;
        cout << "Статус завершения: " << converged << endl;
        cout << "Число процессов MPI: " << processes << endl;
        cout << "Потоков OpenMP на процесс (запрошено): " << THREADS << endl;
        cout << "Фактически потоков на процесс: от " << min_threads
             << " до " << max_threads << endl;
        cout << "Сетка процессов: " << dims[0] << " x " << dims[1] << endl;
    }
    save_solution(dims);
    MPI_Type_free(&column);
    MPI_Comm_free(&grid);
    MPI_Finalize();
    if (converged) {
        return 0;
    }
    return 1;
}
