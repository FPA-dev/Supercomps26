#include <iostream>
#include <fstream>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
using namespace std;


const int M = 80, N = 80;
const double delta = 1e-8;
const double X0 = -3.5, X1 = 3.5, Y0 = -5.5, Y1 = 5.5;
const double hx = (X1-X0)/M, hy = (Y1-Y0)/N;

int rank_id, processes, nx, ny, sx, sy;
int left_rank, right_rank, bottom_rank, top_rank;
MPI_Comm grid;
MPI_Datatype column;
vector<double> halo_host;
double *reduction = nullptr;
const int threads = 128;
int interior, blocks;

enum Metric {
    coefficients, clear_gpu, kernel_apply, kernel_products, kernel_sum,
    kernel_update, kernel_direction, kernel_residual, host_to_device,
    device_to_host, device_to_device, mpi_halo, mpi_dot, mpi_gather, mpi_control,
    csv_write,
    metric_count
};
enum Phase { initialization, iterations_phase, completion, phase_count };
bool profiling = false;
Phase phase = initialization;
double profile_seconds[phase_count][metric_count] = {};
cudaEvent_t event_begin, event_end;

struct HostTimer {
    Metric metric;
    double start;

    explicit HostTimer(Metric m) : metric(m), start(profiling ? MPI_Wtime() : 0) {}
    ~HostTimer() {
        if (profiling) profile_seconds[phase][metric] += MPI_Wtime() - start;
    }
};

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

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

// Перебирает варианты расположения процессов.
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



void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        cerr << "Ранг " << rank_id << ", " << operation << ": "
             << cudaGetErrorString(status) << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void begin_gpu() {
    if (profiling) check_cuda(cudaEventRecord(event_begin), "record CUDA start");
}

void end_gpu(Metric metric) {
    if (!profiling) return;
    check_cuda(cudaEventRecord(event_end), "record CUDA end");
    check_cuda(cudaEventSynchronize(event_end), "wait for CUDA event");
    float ms = 0;
    check_cuda(cudaEventElapsedTime(&ms, event_begin, event_end), "read CUDA time");
    profile_seconds[phase][metric] += ms * 1e-3;
}

Metric copy_metric(cudaMemcpyKind kind) {
    if (kind == cudaMemcpyHostToDevice) return host_to_device;
    if (kind == cudaMemcpyDeviceToHost) return device_to_host;
    return device_to_device;
}

void copy_data(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind,
               const char *operation) {
    HostTimer timer(copy_metric(kind));
    check_cuda(cudaMemcpy(dst, src, bytes, kind), operation);
    if (profiling && kind != cudaMemcpyDeviceToHost)
        check_cuda(cudaDeviceSynchronize(), "finish copy");
}

void select_gpu() {
    MPI_Comm local;
    {
        HostTimer timer(mpi_control);
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank_id,
                            MPI_INFO_NULL, &local);
    }
    int local_rank, local_size;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);

    int visible = 0;
    check_cuda(cudaGetDeviceCount(&visible), "cudaGetDeviceCount");
    
    int gpu = visible == 1 ? 0 : local_rank;
    if (gpu >= visible) {
        cerr << "Ранг " << rank_id << ": нет отдельной доступной GPU" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    check_cuda(cudaSetDevice(gpu), "cudaSetDevice");


    char bus[32] = {};
    check_cuda(cudaDeviceGetPCIBusId(bus, sizeof(bus), gpu), "cudaDeviceGetPCIBusId");
    vector<char> buses(local_size * sizeof(bus));
    {
        HostTimer timer(mpi_control);
        MPI_Allgather(bus, sizeof(bus), MPI_CHAR, buses.data(), sizeof(bus), MPI_CHAR, local);
        MPI_Comm_free(&local);
    }
    for (int other = 0; other < local_rank; ++other) {
        if (strcmp(bus, buses.data() + other * sizeof(bus)) == 0) {
            cerr << "Ранг " << rank_id << ": MPI-ранги используют одну GPU "
                 << bus << ". Выделите по одной GPU на ранг." << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
}

__device__ int inner_id(int k, int ny) {
    return (k / ny + 1) * (ny + 2) + k % ny + 1;
}

__global__ void products(const double *a, const double *c, double *work,
                         int count, int ny) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int index = inner_id(k, ny);
    work[k] = a[index] * c[index];
}


__global__ void sum_pairs(double *work, int count, int step) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int first = k * (2 * step);
    if (first + step < count) work[first] += work[first + step];
}

double dot(const double *a, const double *c) {
    begin_gpu();
    products<<<blocks, threads>>>(a, c, reduction, interior, ny);
    check_cuda(cudaGetLastError(), "products");
    end_gpu(kernel_products);
    begin_gpu();
    for (int step = 1; step < interior; step *= 2) {
        int pairs = (interior + 2*step - 1) / (2*step);
        int pair_blocks = (pairs + threads - 1) / threads;
        sum_pairs<<<pair_blocks, threads>>>(reduction, interior, step);
        check_cuda(cudaGetLastError(), "sum_pairs");
    }
    end_gpu(kernel_sum);
    double local = 0, sum = 0;
    copy_data(&local, reduction, sizeof(local), cudaMemcpyDeviceToHost, "copy local dot");
    {
        HostTimer timer(mpi_dot);
        MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, grid);
    }
    return sum*hx*hy;
}

// Получает значения соседей в дополнительные края массива.
void exchange_host(vector<double> &u) {
    HostTimer timer(mpi_halo);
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


void copy_edge(double *dst, const double *src, bool fixed_i, cudaMemcpyKind kind) {
    size_t pitch = (ny + 2) * sizeof(double);
    size_t width = (fixed_i ? ny : 1) * sizeof(double);
    int height = fixed_i ? 1 : nx;
    HostTimer timer(copy_metric(kind));
    check_cuda(cudaMemcpy2D(dst, pitch, src, pitch, width, height, kind),
               "copy halo edge");
    if (profiling && kind == cudaMemcpyHostToDevice)
        check_cuda(cudaDeviceSynchronize(), "finish halo copy");
}

void exchange(double *u) {
    if (processes == 1) return;
    double *host = halo_host.data();
    if (left_rank != MPI_PROC_NULL)
        copy_edge(host + id(1,1), u + id(1,1), true, cudaMemcpyDeviceToHost);
    if (right_rank != MPI_PROC_NULL)
        copy_edge(host + id(nx,1), u + id(nx,1), true, cudaMemcpyDeviceToHost);
    if (bottom_rank != MPI_PROC_NULL)
        copy_edge(host + id(1,1), u + id(1,1), false, cudaMemcpyDeviceToHost);
    if (top_rank != MPI_PROC_NULL)
        copy_edge(host + id(1,ny), u + id(1,ny), false, cudaMemcpyDeviceToHost);

    exchange_host(halo_host);

    if (left_rank != MPI_PROC_NULL)
        copy_edge(u + id(0,1), host + id(0,1), true, cudaMemcpyHostToDevice);
    if (right_rank != MPI_PROC_NULL)
        copy_edge(u + id(nx+1,1), host + id(nx+1,1), true, cudaMemcpyHostToDevice);
    if (bottom_rank != MPI_PROC_NULL)
        copy_edge(u + id(1,0), host + id(1,0), false, cudaMemcpyHostToDevice);
    if (top_rank != MPI_PROC_NULL)
        copy_edge(u + id(1,ny+1), host + id(1,ny+1), false, cudaMemcpyHostToDevice);
}

__global__ void apply_kernel(const double *u, const double *d, double *result,
                             int count, int ny, double hx2, double hy2) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int index = inner_id(k, ny);
    int stride = ny + 2;
    result[index] = d[index]*u[index]
                    - (u[index-stride] + u[index+stride])/hx2
                    - (u[index-1] + u[index+1])/hy2;
}

void apply(double *u, const double *d, double *result) {
    exchange(u);
    begin_gpu();
    apply_kernel<<<blocks, threads>>>(u, d, result, interior, ny, hx*hx, hy*hy);
    check_cuda(cudaGetLastError(), "apply_kernel");
    end_gpu(kernel_apply);
}

__global__ void update(double *w, double *r, double *z, const double *p,
                       const double *ap, const double *d, double alpha,
                       int count, int ny) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int index = inner_id(k, ny);
    w[index] += alpha*p[index];
    r[index] -= alpha*ap[index];
    z[index] = r[index]/d[index];
}

__global__ void direction(double *p, const double *z, double beta, int count, int ny) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int index = inner_id(k, ny);
    p[index] = z[index] + beta*p[index];
}

__global__ void true_residual(double *r, const double *b, const double *aw,
                              int count, int ny) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int index = inner_id(k, ny);
    r[index] = b[index] - aw[index];
}

// Процесс 0 собирает только итоговое решение и пишет один CSV.
void save_solution(int dims[2], const vector<double> &w) {
    vector<double> local(nx*ny);
    int k = 0;
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            local[k] = w[id(i,j)];
            k++;
        }
    }
    if (rank_id != 0) {
        HostTimer timer(mpi_gather);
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
            HostTimer timer(mpi_gather);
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
    HostTimer timer(csv_write);
    ofstream file("solution_mpi_cuda.csv");
    if (!file) {
        cerr << "Не удалось создать solution_mpi_cuda.csv" << endl;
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
    const auto full_start = Clock::now();
    MPI_Init(&argc, &argv);
    const auto mpi_init_end = Clock::now();
    for (int i = 1; i < argc; ++i)
        if (strcmp(argv[i], "--profile") == 0) profiling = true;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_id);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    int dims[2], periods[2]={0,0}, coords[2];
    if (!choose_grid(dims)) {
        if (rank_id==0) cerr << "Для этой сетки и числа процессов нет допустимого разбиения" << endl;
        MPI_Finalize();
        return 1;
    }
    {
        HostTimer timer(mpi_control);
        MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&grid);
    }
    MPI_Cart_coords(grid,rank_id,2,coords);
    MPI_Cart_shift(grid,0,1,&left_rank,&right_rank);
    MPI_Cart_shift(grid,1,1,&bottom_rank,&top_rank);
    block(M-1,dims[0],coords[0],nx,sx);
    block(N-1,dims[1],coords[1],ny,sy);
    select_gpu();
    if (profiling) {
        check_cuda(cudaEventCreate(&event_begin), "create CUDA start event");
        check_cuda(cudaEventCreate(&event_end), "create CUDA end event");
    }
    int size = (nx + 2)*(ny + 2);
    interior = nx*ny;
    blocks = (interior + threads - 1)/threads;
    halo_host.resize(size);
    vector<double> host_b(size), host_d(size), host_z(size);
    MPI_Type_vector(nx,1,ny+2,MPI_DOUBLE,&column);
    MPI_Type_commit(&column);

    double h = hx;
    if (hy > h) h = hy;
    double eps = h*h;

// инициализация коэффициентов и правой части.
    const double coefficients_start = profiling ? MPI_Wtime() : 0;
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            int gi = sx+i-1, gj = sy+j-1;
            double x = X0 + gi*hx;
            double y = Y0 + gj*hy;
            double t = fraction(x, y);
            double q = (1-t)/(eps*eps);
            int k = id(i,j);
            host_d[k] = 2/(hx*hx) + 2/(hy*hy) + q;
            host_b[k] = t + q*sin(x+y);

            // Граничные значения переносятся в правую часть.
            if (gi == 1)   host_b[k] += sin(X0+y)/(hx*hx);
            if (gi == M-1) host_b[k] += sin(X1+y)/(hx*hx);
            if (gj == 1)   host_b[k] += sin(x+Y0)/(hy*hy);
            if (gj == N-1) host_b[k] += sin(x+Y1)/(hy*hy);
            host_z[k] = host_b[k]/host_d[k];
        }
    }

    if (profiling) profile_seconds[initialization][coefficients] =
        MPI_Wtime() - coefficients_start;

    // Векторы хранятся на GPU до завершения расчёта.
    const size_t bytes = size_t(size)*sizeof(double);
    double *device = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&device), 7*bytes), "allocate vectors");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&reduction), interior*sizeof(double)),
               "allocate reduction");
    double *w = device;
    double *b = w + size;
    double *d = b + size;
    double *r = d + size;
    double *z = r + size;
    double *p = z + size;
    double *ap = p + size;
    begin_gpu();
    check_cuda(cudaMemset(w, 0, bytes), "initial w");
    end_gpu(clear_gpu);
    copy_data(b, host_b.data(), bytes, cudaMemcpyHostToDevice, "copy b");
    copy_data(d, host_d.data(), bytes, cudaMemcpyHostToDevice, "copy d");
    copy_data(z, host_z.data(), bytes, cudaMemcpyHostToDevice, "copy z");
    copy_data(r, b, bytes, cudaMemcpyDeviceToDevice, "initial r");
    copy_data(p, z, bytes, cudaMemcpyDeviceToDevice, "initial p");
    check_cuda(cudaDeviceSynchronize(), "finish initialization");
   
    {
        HostTimer timer(mpi_control);
        MPI_Barrier(grid);
    }
    const auto initialization_end = Clock::now();
    phase = iterations_phase;
    double start = MPI_Wtime();
    double rho = dot(r, z);
    double change = 0;
    int iterations = 0;
    int limit = (M-1)*(N-1);
    bool converged = (rho == 0);

    // реализация метода сопряженных градиентов с диагональным предобусловливанием.
    while (!converged && iterations < limit) {
        apply(p, d, ap);
        double denominator = dot(p, ap);
        if (!(denominator > 0) || !std::isfinite(denominator)) break;
        double alpha = rho/denominator;
        change = fabs(alpha)*sqrt(dot(p, p));
        if (!std::isfinite(change)) break;

        begin_gpu();
        update<<<blocks, threads>>>(w, r, z, p, ap, d, alpha, interior, ny);
        check_cuda(cudaGetLastError(), "update");
        end_gpu(kernel_update);
        iterations++;
        double next = dot(r, z);
        // проверка условия останова по дельта
        if (!std::isfinite(next) || next < 0) break;
        if (change < delta || next == 0) {
            converged = true;
            break;
        }
        begin_gpu();
        direction<<<blocks, threads>>>(p, z, next/rho, interior, ny);
        check_cuda(cudaGetLastError(), "direction");
        end_gpu(kernel_direction);
        rho = next;
    }
    check_cuda(cudaDeviceSynchronize(), "finish iterations");
    double local_seconds = MPI_Wtime() - start;
    const auto iterations_end = Clock::now();
    phase = completion;
    double seconds=0;
    {
        HostTimer timer(mpi_control);
        MPI_Reduce(&local_seconds,&seconds,1,MPI_DOUBLE,MPI_MAX,0,grid);
    }

    // проверка невязки после окончания итераций.
    apply(w, d, ap);
    begin_gpu();
    true_residual<<<blocks, threads>>>(r, b, ap, interior, ny);
    check_cuda(cudaGetLastError(), "true_residual");
    end_gpu(kernel_residual);

    // Коллективные операции вызывают процессы, печатает только нулевой.
    double rr = dot(r, r);
    double bb = dot(b, b);
    double residual;
    if (bb > 0) {
        residual = sqrt(rr / bb);
    } else {
        residual = sqrt(rr);
    }
    vector<double> host_w(size);
    copy_data(host_w.data(), w, bytes, cudaMemcpyDeviceToHost, "copy solution");
    save_solution(dims, host_w);
    check_cuda(cudaFree(reduction), "free reduction");
    check_cuda(cudaFree(device), "free vectors");
    double profile_max[phase_count][metric_count] = {};
    if (profiling) {
        check_cuda(cudaEventDestroy(event_begin), "destroy CUDA start event");
        check_cuda(cudaEventDestroy(event_end), "destroy CUDA end event");
        MPI_Reduce(profile_seconds, profile_max, phase_count*metric_count,
                   MPI_DOUBLE, MPI_MAX, 0, grid);
    }
    MPI_Type_free(&column);
    MPI_Comm_free(&grid);
    const auto finalize_start = Clock::now();
    MPI_Finalize();
    const auto full_end = Clock::now();

    if (rank_id == 0) {
        cout << "Параметры решетки (M x N): " << M << " x " << N << '\n';
        cout << "Итерации: " << iterations << '\n';
        cout << "Время выполнения: " << seconds << " s\n";
        cout << "Норма последнего изменения решения: " << change << '\n';
        cout << "Относительная невязка: " << residual << '\n';
        cout << "Статус завершения: " << converged << '\n';
        cout << "Число процессов MPI: " << processes << '\n';
        cout << "Сетка процессов: " << dims[0] << " x " << dims[1] << '\n';
        cout << "Время инициализации (ранг 0): " << elapsed(full_start, initialization_end) << " s\n";
        cout << "Время MPI_Init (ранг 0): " << elapsed(full_start, mpi_init_end) << " s\n";
        cout << "Время завершения (ранг 0): " << elapsed(iterations_end, full_end) << " s\n";
        cout << "Время MPI_Finalize (ранг 0): " << elapsed(finalize_start, full_end) << " s\n";
        cout << "Полное время (ранг 0): " << elapsed(full_start, full_end) << " s\n";
        if (profiling) {
            const char *names[] = {
                "CPU: coefficients", "CUDA: initial zero", "CUDA: apply",
                "CUDA: products", "CUDA: sum_pairs", "CUDA: update",
                "CUDA: direction", "CUDA: true_residual", "Copy CPU -> GPU",
                "Copy GPU -> CPU", "Copy GPU -> GPU (local)", "MPI: halo",
                "MPI: Allreduce", "MPI: collect solution", "MPI: setup and timing",
                "CSV: write"
            };
            static_assert(sizeof(names)/sizeof(names[0]) == metric_count,
                          "One label is needed for each metric");
            cout << "\nProfile (seconds, max per rank per column):\n"
                 << "Operation\tInitialization\tIterations\tCompletion\n"
                 << scientific << setprecision(6);
            for (int m = 0; m < metric_count; ++m)
                cout << names[m] << '\t' << profile_max[initialization][m] << '\t'
                     << profile_max[iterations_phase][m] << '\t'
                     << profile_max[completion][m] << '\n';
        }
    }
    if (converged) {
        return 0;
    }
    return 1;
}
