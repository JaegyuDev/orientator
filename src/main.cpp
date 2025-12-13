#include <igl/doublearea.h>
#include <igl/per_face_normals.h>
#include <igl/read_triangle_mesh.h>
#include <igl/remove_duplicate_vertices.h>

#include <Eigen/Core>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#define SELF_SUPPORT_ROT 71.2
#define TOTAL_SAMPLES 5000
#define COST_THRESHOLD 0.05

struct FibonacciSphereGenerator {
    int N;
    int i;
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
};

struct MeshData {
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    Eigen::MatrixXd Normals;
    Eigen::VectorXd dblA;
    std::vector<Eigen::Vector3d> Pmin;
};

bool load_and_clean_mesh(const char* filename, MeshData& mesh) {
    if (!igl::read_triangle_mesh(filename, mesh.V, mesh.F)) {
        puts("failed to load mesh");
        return false;
    }

    // Remove duplicate vertices
    Eigen::MatrixXd V_clean;
    Eigen::MatrixXi F_clean;
    Eigen::VectorXi SVI, SVJ;
    igl::remove_duplicate_vertices(mesh.V, mesh.F, 1e-12, V_clean, SVI, SVJ,
                                   F_clean);
    mesh.V = V_clean;
    mesh.F = F_clean;

    // Remove degenerate faces
    igl::doublearea(mesh.V, mesh.F, mesh.dblA);
    std::vector<Eigen::Vector3i> valid_faces;
    double epsilon = 1e-12;
    for (int i = 0; i < mesh.F.rows(); ++i) {
        if (mesh.dblA[i] * 0.5 > epsilon) valid_faces.push_back(mesh.F.row(i));
    }
    F_clean.resize(valid_faces.size(), 3);
    for (int i = 0; i < valid_faces.size(); ++i)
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
        if (v0.z() <= v1.z() && v0.z() <= v2.z())
            mesh.Pmin[i] = v0;
        else if (v1.z() <= v0.z() && v1.z() <= v2.z())
            mesh.Pmin[i] = v1;
        else
            mesh.Pmin[i] = v2;
    }
}

void evaluate_orientations(const MeshData& mesh, Eigen::Vector3d& best_dir,
                           double& best_cost) {
    Eigen::Vector3d Z_hat(0, 0, 1);
    double overhang_cos = std::cos(SELF_SUPPORT_ROT * M_PI / 180.0);
    FibonacciSphereGenerator gen(TOTAL_SAMPLES);

    best_cost = std::numeric_limits<double>::max();

    int sample_index = 0;
    const int bar_width = 50;
    Eigen::Vector3d dir;

    while (gen.next(dir)) {
        sample_index++;
        double progress = double(sample_index) / TOTAL_SAMPLES;
        int pos = int(bar_width * progress);

        // progress bar
        printf("\r[");
        for (int i = 0; i < bar_width; ++i) printf("%c", i < pos ? '#' : ' ');
        printf("] %3d%% [%d/%d]", int(progress * 100), sample_index,
               TOTAL_SAMPLES);

        Eigen::Matrix3d R =
            Eigen::Quaterniond::FromTwoVectors(Z_hat, dir).toRotationMatrix();

        double zmin_rotated = std::numeric_limits<double>::max();
        for (auto& p : mesh.Pmin)
            zmin_rotated = std::min(zmin_rotated, (R * p).z());

        double support_area = 0.0;
        double support_volume = 0.0;
        bool prune = false;

        for (int i = 0; i < mesh.Normals.rows(); i++) {
            Eigen::Vector3d n_rot =
                (R * mesh.Normals.row(i).transpose()).eval();
            Eigen::Vector3d p_rot = R * mesh.Pmin[i];
            if (n_rot.dot(Z_hat) < overhang_cos) {
                support_area += mesh.dblA[i] * 0.5;
                support_volume +=
                    (p_rot.z() - zmin_rotated) * mesh.dblA[i] * 0.5;

                if ((support_volume + 0.5 * support_area) >= best_cost) {
                    prune = true;
                    break;
                }
            }
        }

        if (prune) continue;

        double cost = support_volume * 1.0 + support_area * 0.5;
        if (cost < best_cost) {
            best_cost = cost;
            best_dir = dir;
            if (best_cost < COST_THRESHOLD) break;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        puts("usage: orienter <mesh.(stl|obj|ply)>");
        return 1;
    }

    MeshData mesh;
    if (!load_and_clean_mesh(argv[1], mesh)) return 1;

    compute_face_data(mesh);

    Eigen::Vector3d best_dir;
    double best_cost;
    evaluate_orientations(mesh, best_dir, best_cost);

    Eigen::Matrix3d R =
        Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d(0, 0, 1), best_dir)
            .toRotationMatrix();

    puts("\nRotation matrix to align +Z with best_dir:");
    for (int i = 0; i < 3; i++)
        printf("%.6f %.6f %.6f\n", R(i, 0), R(i, 1), R(i, 2));

    Eigen::Vector3d euler = R.eulerAngles(0, 1, 2);
    printf("Euler angles (rad): %.6f %.6f %.6f\n", euler[0], euler[1],
           euler[2]);
    printf("Euler angles (deg): %.2f %.2f %.2f\n", euler[0] * 180.0 / M_PI,
           euler[1] * 180.0 / M_PI, euler[2] * 180.0 / M_PI);

    return 0;
}
