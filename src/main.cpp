#include <igl/doublearea.h>
#include <igl/per_face_normals.h>
#include <igl/read_triangle_mesh.h>
#include <igl/remove_duplicate_vertices.h>
#include <igl/write_triangle_mesh.h>

#include <Eigen/Core>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "cxxopts.hpp"

namespace fs = std::filesystem;

struct Config {
    double self_support_angle = 71.2;
    int total_samples = 2700;
    double cost_threshold = 0.05;
    int num_threads = 4;
    fs::path input_dir;
    fs::path output_dir;
};

struct MeshData {
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    Eigen::MatrixXd Normals;
    Eigen::VectorXd dblA;
    std::vector<Eigen::Vector3d> Pmin;
};

struct FibonacciSphereGenerator {
    int N, i;
    FibonacciSphereGenerator(int num_samples) : N(num_samples), i(0) {
    }
    bool next(Eigen::Vector3d& dir) {
        if (i >= N) return false;
        double phi = M_PI * (3.0 - std::sqrt(5.0));
        double y = 1.0 - (i / double(N - 1)) * 2.0;
        double radius = std::sqrt(1.0 - y * y);
        double theta = phi * i;
        double x = std::cos(theta) * radius;
        double z = std::sin(theta) * radius;
        dir = Eigen::Vector3d(x, y, z);
        i++;
        return true;
    }
    int current() const {
        return i;
    }
    int total() const {
        return N;
    }
};

struct ThreadProgress {
    std::atomic<bool> active{false};
    std::atomic<int> state{0};  // 0=idle, 1=loading, 2=computing, 3=writing
    std::atomic<int> samples_processed{0};
    std::atomic<int> total_samples{0};
    std::string current_file;
    std::mutex file_mutex;

    void set_file(const std::string& file, int new_state) {
        std::lock_guard<std::mutex> lock(file_mutex);
        current_file = file;
        state = new_state;
        active = true;
        samples_processed = 0;
        total_samples = 0;
    }

    void set_samples(int processed, int total) {
        samples_processed = processed;
        total_samples = total;
    }

    int get_samples_processed() const {
        return samples_processed.load();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(file_mutex);
        current_file.clear();
        active = false;
        state = 0;
        samples_processed = 0;
        total_samples = 0;
    }

    std::tuple<std::string, int, int, int> get_status() {
        std::lock_guard<std::mutex> lock(file_mutex);
        return {current_file, state.load(), samples_processed.load(),
                total_samples.load()};
    }
};

class ProgressReporter {
   private:
    std::atomic<int>& completed;
    int total;
    std::vector<ThreadProgress>& thread_progress;
    std::atomic<bool> running{true};
    std::thread reporter_thread;
    std::chrono::steady_clock::time_point start_time;
    std::atomic<long long> total_samples_processed{0};

    static std::string get_state_symbol(int state) {
        switch (state) {
            case 1:
                return "⟳";
            case 2:
                return "⚙";
            case 3:
                return "✎";
            default:
                return " ";
        }
    }

    static std::string truncate_filename(const std::string& path,
                                         size_t max_len = 35) {
        if (path.length() <= max_len) return path;

        size_t pos = path.find_last_of("/\\");
        std::string filename =
            (pos != std::string::npos) ? path.substr(pos + 1) : path;

        if (filename.length() <= max_len) return filename;
        return "..." + filename.substr(filename.length() - max_len + 3);
    }

    static std::string format_time(int seconds) {
        int h = seconds / 3600;
        int m = (seconds % 3600) / 60;
        int s = seconds % 60;

        if (h > 0) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%dh %dm %ds", h, m, s);
            return buf;
        } else if (m > 0) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%dm %ds", m, s);
            return buf;
        } else {
            char buf[32];
            snprintf(buf, sizeof(buf), "%ds", s);
            return buf;
        }
    }

    void report_loop() {
        const int bar_width = 40;
        bool first_draw = true;
        long long last_sample_count = 0;
        auto last_sample_time = std::chrono::steady_clock::now();
        double samples_per_sec = 0.0;

        while (running || completed < total) {
            int done = completed.load();
            if (!first_draw) {
                printf("\r\033[%dA", (int)thread_progress.size() + 2);
            }
            first_draw = false;

            int percent = (total > 0) ? (done * 100 / total) : 0;
            int filled = (total > 0) ? (done * bar_width / total) : 0;

            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                               now - start_time)
                               .count();
            int eta = (done > 0 && done < total)
                          ? (elapsed * (total - done) / done)
                          : 0;

            long long current_total_samples = 0;
            for (size_t i = 0; i < thread_progress.size(); i++) {
                if (thread_progress[i].active) {
                    current_total_samples +=
                        thread_progress[i].get_samples_processed();
                }
            }

            auto time_since_last =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - last_sample_time)
                    .count() /
                1000.0;
            if (time_since_last > 0.1) {
                long long sample_diff =
                    current_total_samples - last_sample_count;
                samples_per_sec = sample_diff / time_since_last;
                last_sample_count = current_total_samples;
                last_sample_time = now;
            }

            printf("\033[1m");
            printf("Overall Progress: [");
            for (int i = 0; i < bar_width; i++) {
                printf("%c", i < filled ? '=' : ' ');
            }
            printf("] %3d%% (%d/%d)", percent, done, total);

            if (done == total) {
                printf(" | Total: %s", format_time(elapsed).c_str());
            } else {
                printf(" | Elapsed: %s", format_time(elapsed).c_str());
                if (done > 0) {
                    printf(" | ETA: %s", format_time(eta).c_str());
                }
                if (samples_per_sec > 0) {
                    printf(" | %.1f samples/s", samples_per_sec);
                }
            }

            printf("\033[0m");
            printf("\033[K\n");
            printf(
                "──────────────────────────────────────────────────────────────"
                "──────────");
            printf("\033[K\n");

            for (size_t i = 0; i < thread_progress.size(); i++) {
                auto [file, state, samples_done, samples_total] =
                    thread_progress[i].get_status();

                printf("Thread %zu: ", i + 1);

                if (thread_progress[i].active) {
                    printf("%s ", get_state_symbol(state).c_str());

                    const char* state_name = "";
                    switch (state) {
                        case 1:
                            state_name = "Loading  ";
                            break;
                        case 2:
                            state_name = "Computing";
                            break;
                        case 3:
                            state_name = "Writing  ";
                            break;
                    }

                    printf("\033[36m%s\033[0m %s", state_name,
                           truncate_filename(file).c_str());

                    if (state == 2 && samples_total > 0) {
                        int sample_percent =
                            (samples_done * 100) / samples_total;

                        int name_len = strlen(state_name) +
                                       truncate_filename(file).length() + 13;
                        int terminal_width = 110;
                        int sample_text_len = snprintf(
                            nullptr, 0, "[%d/%d samples, %d%%]", samples_done,
                            samples_total, sample_percent);
                        int padding =
                            terminal_width - name_len - sample_text_len;
                        if (padding < 1) padding = 1;

                        printf("%*s\033[90m[%d/%d samples, %d%%]\033[0m",
                               padding, "", samples_done, samples_total,
                               sample_percent);
                    }
                } else {
                    printf("\033[90mIdle\033[0m");
                }

                printf("\033[K\n");
            }

            fflush(stdout);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        printf("\n\033[1;32m✓ All meshes processed successfully!\033[0m\n");
    }

   public:
    ProgressReporter(std::atomic<int>& completed_ref, int total_count,
                     std::vector<ThreadProgress>& threads)
        : completed(completed_ref),
          total(total_count),
          thread_progress(threads),
          start_time(std::chrono::steady_clock::now()) {
        reporter_thread = std::thread(&ProgressReporter::report_loop, this);
    }

    ~ProgressReporter() {
        stop();
    }

    void stop() {
        running = false;
        if (reporter_thread.joinable()) {
            reporter_thread.join();
        }
    }
};

bool load_and_clean_mesh(const std::string& filename, MeshData& mesh) {
    if (!igl::read_triangle_mesh(filename, mesh.V, mesh.F)) return false;

    Eigen::MatrixXd V_clean;
    Eigen::MatrixXi F_clean;
    Eigen::VectorXi SVI, SVJ;
    igl::remove_duplicate_vertices(mesh.V, mesh.F, 1e-12, V_clean, SVI, SVJ,
                                   F_clean);
    mesh.V = V_clean;
    mesh.F = F_clean;

    Eigen::VectorXd dblA;
    igl::doublearea(mesh.V, mesh.F, dblA);
    std::vector<Eigen::Vector3i> valid_faces;
    double epsilon = 1e-12;
    for (int i = 0; i < mesh.F.rows(); i++)
        if (dblA[i] * 0.5 > epsilon) valid_faces.push_back(mesh.F.row(i));
    F_clean.resize(valid_faces.size(), 3);
    for (int i = 0; i < valid_faces.size(); i++)
        F_clean.row(i) = valid_faces[i];
    mesh.F = F_clean;
    return true;
}

void compute_face_data(MeshData& mesh) {
    igl::per_face_normals(mesh.V, mesh.F, mesh.Normals);
    igl::doublearea(mesh.V, mesh.F, mesh.dblA);

    mesh.Pmin.resize(mesh.F.rows());
    for (int i = 0; i < mesh.F.rows(); i++) {
        Eigen::Vector3d v0 = mesh.V.row(mesh.F(i, 0));
        Eigen::Vector3d v1 = mesh.V.row(mesh.F(i, 1));
        Eigen::Vector3d v2 = mesh.V.row(mesh.F(i, 2));
        mesh.Pmin[i] = v0;
        if (v1.z() < mesh.Pmin[i].z()) mesh.Pmin[i] = v1;
        if (v2.z() < mesh.Pmin[i].z()) mesh.Pmin[i] = v2;
    }
}

Eigen::Matrix3d compute_best_orientation(const MeshData& mesh,
                                         const Config& config,
                                         ThreadProgress* progress = nullptr) {
    Eigen::Vector3d best_dir, Z_hat(0, 0, 1);
    double best_cost = std::numeric_limits<double>::max();
    double overhang_cos = std::cos(config.self_support_angle * M_PI / 180.0);
    FibonacciSphereGenerator gen(config.total_samples);

    Eigen::Vector3d dir;
    while (gen.next(dir)) {
        if (progress) {
            progress->set_samples(gen.current(), gen.total());
        }

        Eigen::Matrix3d R =
            Eigen::Quaterniond::FromTwoVectors(Z_hat, dir).toRotationMatrix();

        double zmin_rotated = std::numeric_limits<double>::max();
        for (auto& p : mesh.Pmin)
            zmin_rotated = std::min(zmin_rotated, (R * p).z());

        double support_area = 0.0, support_volume = 0.0;
        bool prune = false;
        for (int i = 0; i < mesh.Normals.rows(); i++) {
            Eigen::Vector3d n_rot =
                (R * mesh.Normals.row(i).transpose()).eval();
            Eigen::Vector3d p_rot = R * mesh.Pmin[i];
            if (n_rot.dot(Z_hat) < overhang_cos) {
                support_area += mesh.dblA[i] * 0.5;
                support_volume +=
                    (p_rot.z() - zmin_rotated) * mesh.dblA[i] * 0.5;
                if (support_area * 0.5 + support_volume >= best_cost) {
                    prune = true;
                    break;
                }
            }
        }
        if (prune) continue;

        double cost = support_volume + 0.5 * support_area;
        if (cost < best_cost) {
            best_cost = cost;
            best_dir = dir;
            if (best_cost < config.cost_threshold) break;
        }
    }
    return Eigen::Quaterniond::FromTwoVectors(Z_hat, best_dir)
        .toRotationMatrix();
}

void process_mesh_queue(int thread_id, std::queue<std::string>& mesh_queue,
                        std::mutex& queue_mutex, std::atomic<int>& progress,
                        std::vector<ThreadProgress>& thread_progress,
                        const Config& config) {
    while (true) {
        std::string filename;
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            if (mesh_queue.empty()) break;
            filename = mesh_queue.front();
            mesh_queue.pop();
        }

        thread_progress[thread_id].set_file(filename, 1);

        MeshData mesh;
        if (!load_and_clean_mesh(filename, mesh)) {
            progress++;
            thread_progress[thread_id].clear();
            continue;
        }

        thread_progress[thread_id].set_file(filename, 2);
        compute_face_data(mesh);

        thread_progress[thread_id].set_samples(0, config.total_samples);

        Eigen::Matrix3d R =
            compute_best_orientation(mesh, config, &thread_progress[thread_id]);

        thread_progress[thread_id].set_file(filename, 3);
        Eigen::MatrixXd V_rot = (R * mesh.V.transpose()).transpose();
        fs::path out_file =
            config.output_dir /
            (fs::path(filename).stem().string() + "_oriented.stl");
        igl::write_triangle_mesh(out_file.string(), V_rot, mesh.F);

        progress++;
        thread_progress[thread_id].clear();
    }
}

int main(int argc, char** argv) {
    Config config;

    try {
        cxxopts::Options options(
            "orienter", "Optimize 3D mesh orientation for 3D printing");

        options.add_options()("i,input",
                              "Input directory containing mesh files",
                              cxxopts::value<std::string>())(
            "o,output", "Output directory for oriented meshes",
            cxxopts::value<std::string>())(
            "a,angle", "Self-support angle in degrees",
            cxxopts::value<double>()->default_value("71.2"))(
            "s,samples", "Number of orientation samples to test",
            cxxopts::value<int>()->default_value("2700"))(
            "t,threads", "Number of worker threads",
            cxxopts::value<int>()->default_value("4"))(
            "c,cost-threshold", "Early termination cost threshold",
            cxxopts::value<double>()->default_value("0.05"))("h,help",
                                                             "Print usage");

        auto result = options.parse(argc, argv);

        if (result.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }

        if (!result.count("input") || !result.count("output")) {
            std::cerr
                << "Error: Both input and output directories are required\n\n";
            std::cout << options.help() << std::endl;
            return 1;
        }

        config.input_dir = result["input"].as<std::string>();
        config.output_dir = result["output"].as<std::string>();
        config.self_support_angle = result["angle"].as<double>();
        config.total_samples = result["samples"].as<int>();
        config.num_threads = result["threads"].as<int>();
        config.cost_threshold = result["cost-threshold"].as<double>();

        if (config.num_threads < 1) {
            std::cerr << "Error: Number of threads must be at least 1\n";
            return 1;
        }
        if (config.total_samples < 100) {
            std::cerr << "Error: Number of samples must be at least 100\n";
            return 1;
        }
        if (config.self_support_angle < 0 || config.self_support_angle > 90) {
            std::cerr << "Error: Self-support angle must be between 0 and 90 "
                         "degrees\n";
            return 1;
        }

    } catch (const cxxopts::exceptions::exception& e) {
        std::cerr << "Error parsing options: " << e.what() << std::endl;
        return 1;
    }

    if (!fs::exists(config.output_dir)) {
        fs::create_directories(config.output_dir);
    }

    std::queue<std::string> mesh_queue;
    for (auto& entry : fs::directory_iterator(config.input_dir)) {
        if (entry.is_regular_file()) {
            std::string ext = entry.path().extension().string();
            if (ext == ".stl" || ext == ".obj" || ext == ".ply")
                mesh_queue.push(entry.path().string());
        }
    }

    int total_meshes = mesh_queue.size();
    std::atomic<int> progress{0};
    std::mutex queue_mutex;
    std::vector<ThreadProgress> thread_progress(config.num_threads);
    std::vector<std::thread> threads;

    ProgressReporter reporter(progress, total_meshes, thread_progress);

    for (int i = 0; i < config.num_threads; i++) {
        threads.emplace_back(process_mesh_queue, i, std::ref(mesh_queue),
                             std::ref(queue_mutex), std::ref(progress),
                             std::ref(thread_progress), std::ref(config));
    }

    for (auto& t : threads) t.join();
    reporter.stop();

    return 0;
}